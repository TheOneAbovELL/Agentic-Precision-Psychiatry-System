"""Zip the LaTeX source (only what the document uses) and prove it builds from a clean folder. Run from thesis/."""
import os
import re
import subprocess
import tempfile
import zipfile

TEX = ["main.tex", "front.tex", "ch1.tex", "ch2.tex", "ch3.tex", "ch4.tex", "ch5.tex", "ch6.tex", "ch7.tex", "refs.tex"]
used = set()
for name in TEX:
    text = open(name, encoding="utf-8").read()
    for figure in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        used.add(figure if "." in figure else figure + ".pdf")
with zipfile.ZipFile("Thesis_LaTeX_Source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in TEX:
        z.write(name)
    for figure in sorted(used):
        z.write("figures/" + figure)

folder = tempfile.mkdtemp()
zipfile.ZipFile("Thesis_LaTeX_Source.zip").extractall(folder)
engine = os.path.join(os.environ["USERPROFILE"], ".tools", "tectonic-0.17.0", "tectonic.exe")
result = subprocess.run([engine, "--keep-logs", "main.tex"], cwd=folder, capture_output=True, text=True)
log = open(os.path.join(folder, "main.log"), encoding="latin-1").read()
print("files in zip:", len(TEX) + len(used), "| clean build exit code:", result.returncode)
print(re.findall(r"Output written on .*", log))
