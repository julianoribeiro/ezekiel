"""H4 sintético com e sem normalização das tabelas no ADOPT (14/12/2026).

Roda a mesma varredura de experiments/synthetic.py duas vezes — ADOPT com as
tabelas normalizadas (mínimo de cada tabela subtraído; padrão desde 14/12) e
sem — e grava em output/h4_normalizado/. Não toca em output/hypotheses/."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ezekiel.dcop import adopt  # noqa: E402
from ezekiel.experiments.hypotheses import to_jsonable  # noqa: E402
from ezekiel.experiments.synthetic import H4Settings, run_h4  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output" / "h4_normalizado"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, norm in (("normalizado", True), ("sem_normalizacao", False)):
        adopt.NORMALIZE = norm
        print(f"=== {name} ===", flush=True)
        res = to_jsonable(run_h4(H4Settings(), progress=lambda r: print(
            f"n={r['n_agents']} dens={r['density']} seed={r['seed']} conv={r['adopt_converged']} "
            f"ciclos={r['adopt_cycles']} msgs={r['adopt_messages']} t={r['adopt_time_s']:.2f}s gap={r['gap']}",
            flush=True)))
        (OUT / f"h4_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
