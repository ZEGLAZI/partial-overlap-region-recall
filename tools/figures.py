"""Recreate the eight main figures from a verified external evaluation archive."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from replay import ROOT, unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New directory outside the repository")
    parser.add_argument("--embed", action="store_true", help="Embed base fonts in figures 2 and 4 via Ghostscript")
    args = parser.parse_args()
    out = args.out.resolve()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ with assertions enabled.")
    if out.exists() or out.is_relative_to(ROOT):
        parser.error("Choose an unused path outside the Git checkout.")
    gs = shutil.which("gs")
    if args.embed and not gs:
        parser.error("Ghostscript is required for --embed.")
    with tempfile.TemporaryDirectory(prefix="recall-plots-") as tmp:
        work = Path(tmp)
        unpack(args.archive.resolve(), work)
        jobs = [
            ("v2/comparison_figure.py", "Fig1.pdf"),
            ("make_record_figure.py", "figures/overlap_record.pdf"),
            ("v2/witness_figure.py", "Fig3.pdf"),
            ("make_results_figure.py", "figures/recall_certification.pdf"),
            ("access_example/figure.py", "Fig5.pdf"),
            ("make_recheck_figure.py", "figures/recheck_path.pdf"),
            ("average/figure.py", "Fig7.pdf"),
            ("reuse/figure.py", "Fig8.pdf"),
        ]
        for number, (script, name) in enumerate(jobs, start=1):
            # Run in a disposable copy. Remove the archived plot first so a no-op cannot pass.
            generated = work/name
            generated.unlink(missing_ok=True)
            params = [] if name.startswith("figures/") else [name]
            subprocess.run([sys.executable, "-B", script, *params], cwd=work, check=True)
            dest = work/f"Fig{number}.pdf"
            if args.embed and number in (2,4):
                subprocess.run([gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                                "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
                                "-dEmbedAllFonts=true", "-dSubsetFonts=true",
                                "-sOutputFile="+str(dest), "-c",
                                "<</NeverEmbed []>> setdistillerparams", "-f",
                                str(generated)], cwd=work, check=True)
            elif generated != dest:
                shutil.copyfile(generated,dest)
            if not dest.read_bytes().startswith(b"%PDF-"):
                raise RuntimeError(f"No valid output from {script}")
        out.mkdir(parents=True, exist_ok=False)
        for number in range(1,9):
            shutil.copyfile(work/f"Fig{number}.pdf",out/f"Fig{number}.pdf")
    print("Recreated figures 1 to 8 in",out)


if __name__ == "__main__":
    main()
