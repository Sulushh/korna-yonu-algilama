@echo off
REM Korna Yonu Asistani: Windows'ta cift tiklayinca acilir
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat python -m venv .venv
if not exist .venv\Scripts\activate.bat goto pythonyok
call .venv\Scripts\activate.bat
python -c "import torchaudio, torchvision, pyroomacoustics, librosa, requests" 2>nul
if errorlevel 1 python -m pip install -r requirements.txt
if errorlevel 1 goto hata
python -m src.veri_indir
if errorlevel 1 goto hata
python -m src.app
pause
exit /b 0
:pythonyok
echo Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.10 veya ustunu kurup yeniden deneyin.
echo Kurulumda "Add Python to PATH" kutusunu isaretleyin.
:hata
pause
exit /b 1
