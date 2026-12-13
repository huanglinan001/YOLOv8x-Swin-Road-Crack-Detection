from pathlib import Path
import argparse, subprocess, shutil, sys
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--compiler');a=p.parse_args()
compiler=a.compiler or shutil.which('g++') or shutil.which('clang++')
if not compiler:raise SystemExit('Specify g++, clang++ or Zig via --compiler')
cmd=[compiler]
if Path(compiler).stem.lower()=='zig':cmd+=['c++']
out=R/'paper_core'/('kmnms_native.dll' if sys.platform=='win32' else 'libkmnms_native.so')
cmd+=['-std=c++17','-O2','-shared','-ffp-contract=off']
if sys.platform!='win32':cmd+=['-fPIC']
elif Path(compiler).stem.lower()=='zig':cmd+=['-target','x86_64-windows-gnu']
cmd+=[str(R/'paper_core/kmnms_cpp.cpp'),'-o',str(out)]
subprocess.run(cmd,check=True);print(out)
