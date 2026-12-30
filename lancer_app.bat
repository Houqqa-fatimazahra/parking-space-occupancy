@echo off
cd /d "%~dp0"
if exist ".venv\pret.txt" goto lancer
echo Premiere installation : quelques minutes, internet necessaire.
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if not exist ".venv\Scripts\python.exe" goto erreur
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto erreur
echo ok> ".venv\pret.txt"
:lancer
".venv\Scripts\python.exe" -m streamlit run app.py
pause
exit /b
:erreur
echo.
echo L'installation a echoue. Verifie internet et Python 3.10 ou plus recent.
pause
