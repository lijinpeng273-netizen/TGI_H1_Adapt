"""Synchronous, restartable evaluation and bounded tuning of H1 training."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

from .config import REPO
from .optim import cosine_lr


TGI = Path(REPO)
FPM = TGI.parent / "fpm"
TERRAINS = (
    "flat drop:0.10 drop:0.15 drop:0.20 stairs stairs:0.15 stairs:0.20 stairs:0.25 "
    "blocks blocks:0.22 stones:0.10 stones:0.20 stones:0.10:0.35 stones:0.17:0.28 "
    "stones:0.25:0.20 fpmstones:0.3 fpmstones:0.6 fpmstones:0.9 fpmstones:1.0 "
    "pit:0.10 pit:0.20 pit:0.30 pit:0.40 stones:0.20:0.20 noise:0.15:0.1 noise:0.20:0.2"
).split()
FOCUS = ("stairs:0.20", "fpmstones:0.6", "fpmstones:1.0")
METRICS = ("wm_err8", "contact_acc", "pi_gradnorm", "vel_err", "term_frac", "terrain_level")
FORCE_METRICS = ("p95_n", "p99_n", "over_fraction", "wm_vector_error_n")
SEED = 0
MIN_SAMPLES = 30


def atomic_text(path: Path, content: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def save_json(path: Path, data: dict) -> None:
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def training_window(path: Path, step: int, metrics=METRICS, *, width: int) -> dict:
    with path.open(newline="") as source:
        rows = {int(row["iteration"]): row for row in csv.DictReader(source)
                if row["iteration"].isdigit() and step - width < int(row["iteration"]) <= step}
    values = {key: [float(row[key]) for row in rows.values() if row.get(key)] for key in metrics}
    return {
        "rows": len(rows),
        "nonfinite": [key for key, series in values.items() if any(not math.isfinite(x) for x in series)],
        "median": {key: median(series) if series and all(math.isfinite(x) for x in series) else None
                   for key, series in values.items()},
    }


def physx_metrics(path: Path) -> dict:
    rows = {}
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r"^(\[.*?\]|\S+)\s+(?:(?:train|ood|flat)\s+)?"
                         r"(nan|\d+\.\d+)\s+(nan|\d+\.\d+)\s+(\d+)\s*$", line)
        if match:
            name, success, falls, count = match.groups()
            rows[name] = {"success": None if success == "nan" else float(success),
                          "falls": None if falls == "nan" else float(falls), "n": int(count)}
    if len([name for name in rows if not name.startswith("[")]) != 13 or not {"[all]", "[sparse]"} <= rows.keys():
        raise ValueError("PhysX results are missing terrain or aggregate rows")
    return rows


def mujoco_metrics(path: Path) -> dict:
    result = load_json(path)
    summary = result["summary"]
    if set(summary) != set(TERRAINS) or any(row["episodes"] <= 0 for row in summary.values()):
        raise ValueError("MuJoCo results are missing terrain samples")
    return {name: {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                   for k, v in row.items()} for name, row in summary.items()}


def paired_regression(current: Path, previous: Path) -> bool:
    def scores(path):
        data = load_json(path)["episodes"]
        return {(row["terrain"], row["seed"], tuple(row["cmd"])): float(row["alive"])
                for row in data if row["terrain"] in FOCUS}
    before, after = scores(previous), scores(current)
    if len(before) < MIN_SAMPLES or before.keys() != after.keys():
        return False
    return mean(before[k] - after[k] for k in before) >= 0.08


def compare_history(current, history):
    def score(row):
        return mean(row["mujoco"][terrain]["crossed"] for terrain in FOCUS)

    if not current["mujoco"]:
        return {}
    previous = [row for row in history if row["mujoco"]]
    if not previous:
        return {}
    best = max(previous, key=score)
    return {"count": len(previous), "current": score(current), "previous": score(previous[-1]),
            "baseline": score(previous[0]), "median": median(score(row) for row in previous),
            "best": score(best), "best_iteration": best["iteration"]}


def parameter_changes(decision):
    if "changes" in decision:
        return decision["changes"]
    return [decision] if "parameter" in decision else []


def decide(current: dict, history: list[dict], finished: bool, paired_drop: bool) -> dict:
    def hold(reason):
        return {"reason": reason}

    if finished:
        return hold("末轮评估，汇总检查点和策略。")
    if not history:
        return hold("建立 H1 基线。")
    previous = history[-1]
    now = current["training"]
    a = current["physx"].get("[all]", {})
    b = previous["physx"].get("[all]", {})
    if current.get("physx_notes") or previous.get("physx_notes"):
        return hold("PhysX 样本覆盖不足或结果重复，暂缓依据两引擎结果调参。")
    if current["errors"] or previous["errors"] or now["nonfinite"] or previous["training"]["nonfinite"]:
        return hold("评估或训练统计存在缺失或非有限值，在下一节点复核。")
    if min(a.get("n", 0), b.get("n", 0)) < MIN_SAMPLES or not all(
        row[key] is not None for row in (a, b) for key in ("success", "falls")
    ):
        return hold("PhysX 有效回合不足，在下一节点复核。")
    physx_drop = b["success"] - a["success"] >= 5 or a["falls"] - b["falls"] >= 5
    if not (physx_drop and paired_drop):
        return hold("两引擎未同时观察到达到阈值的退化，继续跟踪。")

    comparison = current.get("history_comparison", {})
    if comparison.get("count", 0) >= 3 and comparison["current"] >= comparison["median"]:
        return hold("近期两引擎表现回落，重点地形通过率仍达到历次中位水平，保留参数，下一节点复核。")

    new, old = now["median"], previous["training"]["median"]
    changes = []
    prior = parameter_changes(previous["decision"])
    if prior:
        for change in prior:
            key = change["parameter"]
            target = "wm_err8" if key == "wm_batches" else "pi_gradnorm"
            if (not change.get("reverted") and new[target] is not None and old[target] is not None
                    and new[target] >= old[target] * 0.95):
                changes.append({"parameter": key, "old": change["new"], "new": change["old"],
                                "reverted": True, "reason": f"{target} 未回落且两引擎表现继续退化。"})
        return {"changes": changes, "reason": "逐项复核上一节点的参数调整。"}

    if len(history) < 2:
        return hold("首次观察到跨引擎退化，待下一节点确认训练指标趋势。")
    older = history[-2]["training"]["median"]
    if any(series[key] is None for series in (new, old, older)
           for key in ("wm_err8", "contact_acc", "pi_gradnorm")):
        return hold("连续窗口的训练统计不足。")
    config = current["parameters"]
    if (new["wm_err8"] >= old["wm_err8"] * 1.10 > older["wm_err8"] * 1.10
            and old["contact_acc"] > new["contact_acc"]
            and older["contact_acc"] - new["contact_acc"] >= 0.02
            and config["wm_batches"] == 8):
        changes.append({"parameter": "wm_batches", "old": 8, "new": 10,
                        "reason": "八步误差连续上升，同时接触准确率下降。"})
    # With deteriorating dynamics, require additional evidence in simulator tracking
    # before also changing the policy learning rate.
    stable_model = (abs(new["wm_err8"] - old["wm_err8"]) <= 0.05 * old["wm_err8"]
                    and abs(new["contact_acc"] - old["contact_acc"]) <= 0.01)
    tracking = [series.get("vel_err") for series in (older, old, new)]
    tracking_worse = (all(value is not None for value in tracking)
                      and tracking[2] >= tracking[1] * 1.10 and tracking[1] > tracking[0])
    if ((stable_model or (changes and tracking_worse))
            and new["pi_gradnorm"] >= old["pi_gradnorm"] * 1.25 and old["pi_gradnorm"] > older["pi_gradnorm"]
            and math.isclose(config["pi_lr"], 2e-4)):
        changes.append({"parameter": "pi_lr", "old": config["pi_lr"], "new": 1.5e-4,
                        "reason": "策略梯度连续放大，且" + ("速度跟踪连续退化。" if tracking_worse else "世界模型近期稳定。")})
    return {"changes": changes, "reason": ("结合历史表现和两引擎退化证据调整参数。" if changes
                                         else "训练指标不足以确定调参方向。")}


class Supervision:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg.log_dir)
        self.nodes = self.root / "supervision"
        self.nodes.mkdir(exist_ok=True)
        self.report = self.root / "H1_TGI_训练监管记录.md"

    def history(self, before: int) -> list[dict]:
        return [load_json(path) for path in sorted(self.nodes.glob("*/decision.json"))
                if int(path.parent.name) < before]

    def restore(self, step: int) -> None:
        for node in self.history(step + 1):
            decision = node["decision"]
            for change in parameter_changes(decision):
                setattr(self.cfg, change["parameter"], change["new"])
        self.write_report()

    def run(self, step: int) -> None:
        cfg = self.cfg
        node = self.nodes / f"{step:06d}"
        node.mkdir(exist_ok=True)
        completed = node / "decision.json"
        if completed.is_file():
            self.restore(step)
            return
        checkpoint = self.root / f"ckpt_{step:06d}.pt"
        export = self.root / f"export_{step:06d}"
        archive = node / "resume.pt"
        if not archive.exists():
            os.link(self.root / "last.pt", archive)
        save_json(node / "parameters.json", vars(cfg))
        print(f"[supervision] iteration {step}: evaluation started", flush=True)
        result = {"iteration": step, "parameters": vars(cfg).copy(), "errors": [],
                  "training": training_window(self.root / "train_log.csv", step, width=cfg.supervise_every),
                  "forces": training_window(self.root / "foot_force.csv", step, FORCE_METRICS, width=cfg.supervise_every),
                  "mujoco": {}, "physx": {}, "checkpoint": str(checkpoint), "export": str(export)}
        env_cpu = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        manifest = export / "exported/deploy.json"
        actor = export / f"model_{step}.pt"

        def read_export():
            info = load_json(manifest)
            artifacts = [actor, export / "exported/policy.onnx"]
            if info.get("perception") == "predicted":
                artifacts.extend([export / f"foot_model_{step}.pt", export / "exported/foot_model.onnx"])
            if info["robot"] != "h1" or info["iteration"] != step or not all(p.is_file() for p in artifacts):
                raise ValueError("Incomplete H1 export")
            return info

        if self.stage(node, "export", TGI, ["scripts/export.py", "--ckpt", str(checkpoint), "--out", str(export)],
                      env_cpu, read_export, result["errors"]):
            result["mujoco"] = self.stage(
                node, "mujoco", TGI,
                ["scripts/sim2sim.py", "--export_dir", str(export), "--terrains", *TERRAINS,
                 "--repeats", "4", "--seconds", "20", "--workers", "12", "--out", str(node / "mujoco.json")],
                env_cpu, lambda: mujoco_metrics(node / "mujoco.json"), result["errors"])
            result["physx"] = self.stage(
                node, "physx", FPM,
                ["scripts/validate_locomotion.py", "--headless", "--task", "FPM-H1-Validate-Locomotion-v0",
                 "--device", "cpu", "--num_envs", "260", "--num_steps", "1100", "--save_results",
                 "--checkpoint", str(actor), f"env.seed={SEED}"],
                {"FPM_PHYSICS": "physx", "FPM_PHYSX_SMALL": "1", "PYTHONHASHSEED": str(SEED)},
                lambda: physx_metrics(node / "physx.log"), result["errors"])
        history = self.history(step)
        result["physx_notes"] = []
        if result["physx"]:
            covered = sum(row["n"] > 0 for key, row in result["physx"].items() if not key.startswith("["))
            if covered < 13:
                result["physx_notes"].append(f"PhysX 仅有 {covered}/13 种地形提供有效回合。")
            saved = export / "locomotion_validation.pt"
            if saved.is_file():
                result["physx_digest"] = sha256(saved.read_bytes()).hexdigest()
                if any(row.get("physx_digest") == result["physx_digest"] for row in history):
                    result["physx_notes"].append("PhysX 逐回合结果与较早检查点的存档完全相同。")
            else:
                result["physx_notes"].append("PhysX 缺少逐回合结果文件。")
        paired_drop = bool(history and result["mujoco"] and history[-1]["mujoco"] and paired_regression(
            node / "mujoco.json", self.nodes / f'{history[-1]["iteration"]:06d}' / "mujoco.json"))
        result["history_comparison"] = compare_history(result, history)
        decision = decide(result, history, step == cfg.iterations, paired_drop)
        for change in parameter_changes(decision):
            change["effective_iteration"] = step + 1
            if change["parameter"] == "pi_lr":
                change["effective_lr"] = cosine_lr(change["new"], step, cfg.lr_decay_iters)
        result["decision"] = decision
        result["time"] = datetime.now().astimezone().isoformat(timespec="seconds")
        save_json(completed, result)
        self.restore(step)
        save_json(self.root / "args.json", vars(cfg))
        print(f"[supervision] iteration {step}: {decision['reason']}", flush=True)

    @staticmethod
    def stage(node, name, cwd, args, env, read, errors):
        command = [sys.executable, "-u", *args]
        save_json(node / f"{name}_command.json", {"argv": command, "cwd": str(cwd), "env": env})
        done = node / f"{name}.done"
        log = node / f"{name}.log"
        if done.exists():
            try:
                return read()
            except (ValueError, KeyError, OSError):
                done.unlink()
        for attempt in range(1, 3):
            try:
                with log.open("w") as output:
                    subprocess.run(command, cwd=cwd, env={**os.environ, **env}, stdout=output,
                                   stderr=subprocess.STDOUT, check=True, timeout=3600)
                metrics = read()
                done.touch()
                return metrics
            except (subprocess.SubprocessError, ValueError, KeyError, OSError) as exc:
                if log.exists():
                    log.replace(node / f"{name}.attempt{attempt}.log")
                reason = str(exc)
                print(f"[supervision] {name} attempt {attempt}: {reason}", flush=True)
        errors.append(f"{name} 两次验证失败，见日志。")
        return {}

    def write_report(self):
        cfg = self.cfg
        history = self.history(cfg.iterations + 1)
        lines = ["# H1 TGI 训练监管记录", "",
                 f"训练配置为 {cfg.num_envs:,} 个并行环境，{cfg.vram_gb:g} GB 显存预算，共 {cfg.iterations:,} 轮。",
                 f"世界模型批量为 {cfg.wm_batch:,}，策略想象批量为 {cfg.pi_batch:,}。",
                 f"每 {cfg.supervise_every:,} 轮做一次同步评估。", "",
                 "MuJoCo 使用固定地形、命令和种子，每地形 4 组重复。"
                 f"PhysX 使用 260 个 CPU 环境、1,100 步和环境种子 {SEED}，"
                 "其跌倒率排除不足 3 秒即跌倒的回合。", "",
                 "调参依据包括相同 MuJoCo 回合的平均存活率下降至少 8 个百分点，"
                 "并且 PhysX 全部地形的距离完成度下降或跌倒率增加至少 5 个百分点。", "",
                 "## 各节点", ""]
        if not history:
            lines.append("等待第一个评估节点。")
        for i, row in enumerate(history):
            step, decision = row["iteration"], row["decision"]
            lines.extend([f"### 第 {step:,} 轮", "", f"完成时间 {row['time']}。",
                          f"检查点 `ckpt_{step:06d}.pt`，原始结果 `supervision/{step:06d}/`。", ""])
            for key in FOCUS:
                item = row["mujoco"].get(key)
                if item:
                    error = f"{item['lin_err']:.3f}" if item["lin_err"] is not None else "缺失"
                    lines.append(f"- MuJoCo `{key}` 通过 {item['crossed']:.1%}，存活 {item['survival']:.1%}，"
                                 f"线速度误差 {error}，{item['episodes']} 回合。")
            for key in ("[all]", "[sparse]"):
                item = row["physx"].get(key)
                if item and item["success"] is not None:
                    lines.append(f"- PhysX {key} 完成度 {item['success']:.1f}%，跌倒率 {item['falls']:.1f}%，"
                                 f"{item['n']} 个有效回合。")
            comparison = row.get("history_comparison", {})
            if comparison:
                lines.append(f"- MuJoCo 重点地形平均通过率：本次 {comparison['current']:.1%}，"
                             f"首次 {comparison['baseline']:.1%}，上个有效节点 {comparison['previous']:.1%}，"
                             f"前 {comparison['count']} 个有效节点中位数 {comparison['median']:.1%}，"
                             f"历史最高 {comparison['best']:.1%}（第 {comparison['best_iteration']:,} 轮）。")
            previous = history[i - 1]["training"]["median"] if i else {}
            stats = []
            for key, value in row["training"]["median"].items():
                older = previous.get(key)
                if value is not None:
                    delta = f"（较上一节点 {value - older:+.3g}）" if older is not None else ""
                    stats.append(f"`{key}` {value:.4g}{delta}")
            lines += ["- 训练窗口中位数为 " + ("，".join(stats) or "缺失") + "。",
                      f"- 当前段的 `wm_batches` 为 {row['parameters']['wm_batches']}，"
                      f"`pi_lr` 为 {row['parameters']['pi_lr']:g}。"]
            force = row.get("forces", {}).get("median", {})
            parts = [f"`{key}` {value:.4g}" for key, value in force.items() if value is not None]
            if parts:
                lines.append("- 足底加载窗口中位数为 " + "，".join(parts) + "。")
            for error in row["errors"] + row.get("physx_notes", []):
                lines.append(f"- {error}")
            if row["training"]["nonfinite"]:
                lines.append("- 非有限指标包括 " + "、".join(row["training"]["nonfinite"]) + "。")
            lines.append(f"- {decision['reason']}")
            for change in parameter_changes(decision):
                lines.append(f"- 第 {change['effective_iteration']:,} 轮起，"
                             f"`{change['parameter']}` 从 {change['old']:g} 调为 {change['new']:g}。"
                             f"{change['reason']}")
                if "effective_lr" in change:
                    lines.append(f"- 首轮实际策略学习率为 {change['effective_lr']:.6g}。")
            lines.append("")
        if history and history[-1]["iteration"] == cfg.iterations:
            self.final_summary(lines, history)
        atomic_text(self.report, "\n".join(lines) + "\n")

    @staticmethod
    def final_summary(lines, history):
        lines += ["## 最终总结", "", f"已记录 {len(history)} 个评估节点。"]
        digests = Counter(row.get("physx_digest") for row in history)
        valid = [row for row in history if row["mujoco"] and row["physx"].get("[all]", {}).get("n", 0) >= MIN_SAMPLES
                 and row["physx"]["[all]"]["success"] is not None and not row.get("physx_notes")
                 and digests[row.get("physx_digest")] == 1]
        if valid:
            def rank(row):
                total = row["physx"]["[all]"]
                stones = [row["mujoco"][key] for key in FOCUS[1:]]
                return (round(total["success"]), -total["falls"],
                        mean(x["crossed"] for x in stones), mean(x["survival"] for x in stones))
            best = max(valid, key=rank)
            trend = " → ".join(f"{row['iteration']:,} 轮 {row['physx']['[all]']['success']:.1f}%" for row in valid)
            weak = sorted((k for k in TERRAINS if k != "flat"), key=lambda k: best["mujoco"][k]["survival"])[:3]
            lines += ["", f"PhysX 全部地形距离完成度变化为 {trend}。",
                      f"选用第 {best['iteration']:,} 轮的策略。检查点为 `{best['checkpoint']}`，"
                      f"ONNX 为 `{best['export']}/exported/policy.onnx`，"
                      f"末轮检查点为 `{history[-1]['checkpoint']}`。",
                      "所选策略在 MuJoCo 中存活率最低的三项为 " + "、".join(
                          f"`{key}`（{best['mujoco'][key]['survival']:.1%}）" for key in weak) + "。"]
        else:
            candidates = [row for row in history if row["mujoco"]]
            if candidates:
                best = max(candidates, key=lambda row: mean(row["mujoco"][t]["crossed"] for t in FOCUS))
                lines.append(f"按 MuJoCo 重点地形平均通过率，第 {best['iteration']:,} 轮为候选。"
                             f"ONNX 为 `{best['export']}/exported/policy.onnx`。"
                             "PhysX 样本或区分度不足，跨引擎排名待验证。")
            else:
                lines.append("有效评估数据不足，无法选出最佳策略。")
        changes = [(i, row, change) for i, row in enumerate(history[:-1])
                   for change in parameter_changes(row["decision"])]
        for i, row, change in changes:
            key = change["parameter"]
            target = "wm_err8" if key == "wm_batches" else "pi_gradnorm"
            before = row["training"]["median"][target]
            after = history[i + 1]["training"]["median"][target]
            lines.append(f"第 {row['iteration']:,} 轮调整 `{key}` 后，"
                         f"下一节点的 `{target}` 从 {before} 变为 {after}。")
        if not changes:
            lines.append("训练完成时无参数调整记录。")
        lines += ["", f"{len(history) - len(valid)} 个节点缺少可用于排名的两引擎结果。"
                  "单次训练中的前后变化仅作关联记录，PhysX 跌倒率仍受回合筛选影响。", ""]
