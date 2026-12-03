#!/bin/sh
# runs inside tobix/pywine (Windows Python under Wine)
set -e
export WINEDEBUG=-all
wine python -m pip install -q -r /src/build_tools/requirements-win.txt 2>&1 | tail -3
mkdir -p /tmp/w && cd /tmp/w
cp /src/build_tools/launcher.py .
wine python /src/build_tools/make_module.py /src/NIL_DGR_ML_Generation_Tool.py nil_app.py
wine python -m PyInstaller --log-level WARN --noconfirm --onefile --name NIL_Tool --paths . --hidden-import nil_app \
  --collect-all gradio --collect-all gradio_client --collect-all safehttpx --collect-all groovy \
  --collect-all plotly --collect-all xgboost --collect-all iapws --collect-all sklearn --hidden-import scipy.special._cdflib \
  launcher.py
cp dist/NIL_Tool.exe /out/
