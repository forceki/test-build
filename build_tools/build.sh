#!/bin/sh
# usage (inside the build container): build.sh <python>
set -e
PY="$1"
$PY -m pip install -q -r /src/build_tools/requirements.txt
mkdir -p /tmp/w && cd /tmp/w
cp /src/build_tools/launcher.py .
$PY /src/build_tools/make_module.py /src/NIL_DGR_ML_Generation_Tool.py nil_app.py
$PY -m PyInstaller --noconfirm --onefile --name NIL_Tool --paths . --hidden-import nil_app \
  --collect-all gradio --collect-all gradio_client --collect-all safehttpx --collect-all groovy \
  --collect-all plotly --collect-all xgboost --collect-all iapws --collect-all sklearn \
  --collect-submodules scipy launcher.py
cp dist/NIL_Tool* /out/
