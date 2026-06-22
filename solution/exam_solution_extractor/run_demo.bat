@echo off
set INPUT_DIR=%~1
set OUTPUT_DIR=%~2
if "%INPUT_DIR%"=="" set INPUT_DIR=.
if "%OUTPUT_DIR%"=="" set OUTPUT_DIR=demo_results

py extract_answers.py "%INPUT_DIR%" --format both --output-dir "%OUTPUT_DIR%" --expected-questions 100 --strict --verbose
