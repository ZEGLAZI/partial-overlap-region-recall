"""Redraw the study figures from a completed numerical replay."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import inputs
from inputs import ROOT, prepare
from replay import verify_results


def photographs(work, directory):
    # The numerical experiment never reads RGB pixels.
    info = json.loads((inputs.RECORDS/'potholes/fan_rgb_blobs.json').read_bytes())
    checks = json.loads((inputs.RECORDS/'checks/photos.json').read_bytes())
    dest = work/'access_example/photos'
    dest.mkdir()
    for name, digest in checks.items():
        relative = 'dataset2/rgb/'+name
        if directory is not None:
            data = (directory/name).read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/{info['repository_full_name']}/{info['ref']}/{relative}"
            with urlopen(url, timeout=90) as reply:
                data = reply.read(12*1024*1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Unexpected photograph: {relative}')
        (dest/name).write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir",type=Path,required=True,help="Directory from a completed --run all")
    parser.add_argument("--out",type=Path,required=True,help="New directory outside the checkout")
    parser.add_argument("--embed",action="store_true",help="Embed fonts for figures 2 and 4 via Ghostscript")
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--photos",type=Path,help="Folder with 05.png, 27.png and 29.png from series 2")
    options.add_argument("--download",action="store_true",help="Retrieve the three original photographs for Fig. 5")
    parser.add_argument('--records',type=Path,default=inputs.RECORDS)
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'recall-cache')
    args = parser.parse_args()
    inputs.configure(args.records)
    out, source = args.out.resolve(), args.workdir.resolve()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ with assertions enabled.")
    if out.exists() or out.is_relative_to(ROOT):
        parser.error("Choose an unused path outside the Git checkout.")
    gs = shutil.which("gs")
    if args.embed and not gs:
        parser.error("Ghostscript is required for --embed.")
    with tempfile.TemporaryDirectory(prefix="recall-plots-") as tmp:
        work = Path(tmp)/"draw"
        prepare(work,args.cache.resolve(),False)
        subprocess.run([sys.executable,"-B","average/rebuild.py"],cwd=work,check=True)
        # Execute only scripts from the checkout. Read numerical data from the preceding run.
        for item in [*json.loads((ROOT/'docs/output-sha256.json').read_bytes()),
                     'experiment/results/witnesses_100.json', 'experiment/results/paired_ranking_witnesses.csv',
                     'curator/inputs/witnesses.json','curator/transfer/witnesses.json','v2/mot15_full/witnesses.json']:
            (work/item).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/item,work/item)
        verify_results(work,'all')
        if args.download or args.photos:
            photographs(work,args.photos)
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
            if number==5 and not (args.photos or args.download):
                continue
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
            if number==5 and not (args.photos or args.download):
                continue
            shutil.copyfile(work/f"Fig{number}.pdf",out/f"Fig{number}.pdf")
    if args.photos or args.download:
        print("Recreated figures 1 to 8 in",out)
    else:
        print("Recreated figures 1–4 and 6–8 in",out)
        print("For Fig. 5, use --download or --photos with the original photographs.")


if __name__ == "__main__":
    main()
