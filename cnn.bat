@echo off
rem Ruleaza doar CNN pe un exemplu si compara cu algoritmul.  Utilizare:  .\cnn [fisier] [pasi]
rem   Fisierul: prima linie "game: forest_fire", apoi matricea.
rem   .\cnn                  -> exemplul inclus, 1 pas
rem   .\cnn my_grid.txt      -> exemplul din fisier, 1 pas
rem   .\cnn my_grid.txt 3    -> exemplul din fisier, 3 pasi
rem   .\cnn my_grid.txt 500  -> 500 pasi (max 1000): ultimul pas + rezumat
rem   .\cnn my_grid.txt 50 all -> afiseaza fiecare din cei 50 de pasi
setlocal
set PYTHONIOENCODING=utf-8
set ARGS=--model cnn
if not "%~1"=="" set ARGS=%ARGS% "%~1"
if not "%~2"=="" set ARGS=%ARGS% --steps %~2
if /i "%~3"=="all" set ARGS=%ARGS% --all
"%~dp0.venv\Scripts\python.exe" "%~dp0nn_forest_fire\predict_one.py" %ARGS%
