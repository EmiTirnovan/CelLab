@echo off
rem Ruleaza doar MLP pe un exemplu si compara cu algoritmul.  Utilizare:  .\mlp [fisier] [pasi]
rem   Fisierul: prima linie "game: forest_fire", apoi matricea.
rem   .\mlp                  -> exemplul inclus, 1 pas
rem   .\mlp my_grid.txt      -> exemplul din fisier, 1 pas
rem   .\mlp my_grid.txt 3    -> exemplul din fisier, 3 pasi
setlocal
set PYTHONIOENCODING=utf-8
set ARGS=--model mlp
if not "%~1"=="" set ARGS=%ARGS% "%~1"
if not "%~2"=="" set ARGS=%ARGS% --steps %~2
"%~dp0.venv\Scripts\python.exe" "%~dp0nn_forest_fire\predict_one.py" %ARGS%
