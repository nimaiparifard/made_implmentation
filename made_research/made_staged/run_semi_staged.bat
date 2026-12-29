@echo off
setlocal EnableDelayedExpansion
REM =============================================================================
REM SEMI-SUPERVISED final study (D1 / D2 / MAD-E, with and without augmentation) in the STAGED way, instead of run_semi_v3.py which trains
REM everything of a configuration inside ONE process (dense n x n matrices + allocator growth = 11 GB of VRAM on PubMed / WikiCS).
REM
REM   for every missing (dataset, arm, repeat[, LoRA replica]):
REM     STAGE 1  one PROCESS per axis (init encoder view propagation input objective), every member trained one at a time, logits + GNN weights saved
REM              under artifacts\made_logits\<dataset>\llama_3.2_1B_semi-<arm>_seed<lora|0>_rep<r>\<axis>\   (resumable member by member)
REM     STAGE 2  combine the SAVED logits: D1 (init axis), D2 (S2+S4 members), MAD-E (all 68) -> uniform / screened / learnable   (no GNN, no embeddings)
REM     COLLECT  rows are written to tags_data_augmentation\semi_study\results\semi_v3{TAG}.csv, exactly like run_semi_v3.py (progress.py / report unchanged)
REM
REM Env (defaults = PubMed + WikiCS final study of run_paper_tasks.bat):  SEMI_DATASETS=pubmed wikics   SEMI_TAG=_pubwiki   SEMI_SMALL=1   SEMI_REPS=2
REM                                                                       LORA_SEEDS=none   (Cora / CiteSeer: SEMI_TAG=  SEMI_SMALL=0  LORA_SEEDS=none 43 44)
REM Do not run it at the same time as another GPU job.   NOPAUSE=1 suppresses the final pause.
REM =============================================================================
cd /d "%~dp0..\.."
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set WANDB_DISABLED=true
if not defined SEMI_DATASETS set SEMI_DATASETS=pubmed wikics
set SEMI_DATASETS=%SEMI_DATASETS:,= %
if not defined SEMI_TAG set SEMI_TAG=_pubwiki
if "%SEMI_TAG%"=="none" set SEMI_TAG=
if not defined SEMI_SMALL set SEMI_SMALL=1
if not defined SEMI_REPS set SEMI_REPS=2
if not defined LORA_SEEDS set LORA_SEEDS=none
set FILT=/C:"Loaded GNN" /C:"[set_mgnn_cfg]" /C:"[OK] Loaded" /C:"Training Edge" /C:"====" /C:"Learning curves" /C:"Message passing" /C:"Number of GNN" /C:"Edge dataset" /C:"Train edges" /C:"Val/Test edges" /C:"Loaded link"
set AXES=init encoder view propagation input objective

set N=0
for /f "tokens=1-4" %%a in ('python -m made_research.made_staged.semi_cfg --todo --datasets %SEMI_DATASETS% --tag "%SEMI_TAG%" --small %SEMI_SMALL% --reps %SEMI_REPS% --lora_seeds %LORA_SEEDS%') do set /a N+=1
echo ###############  START %DATE% %TIME%   %N% combination(s) still missing  (datasets: %SEMI_DATASETS%, tag: "%SEMI_TAG%")  ###############
set K=0
for /f "tokens=1-4" %%a in ('python -m made_research.made_staged.semi_cfg --todo --datasets %SEMI_DATASETS% --tag "%SEMI_TAG%" --small %SEMI_SMALL% --reps %SEMI_REPS% --lora_seeds %LORA_SEEDS%') do (
  set /a K+=1
  echo.
  echo ###############  [!K!/%N%]  dataset %%a   arm %%b   repeat %%c   LoRA replica %%d  ###############
  call :one %%a %%b %%c %%d
)
echo.
echo ###############  DONE  %DATE% %TIME%  ###############
if not defined NOPAUSE pause
endlocal
goto :eof

:one
set DS=%1
set SLUG=%2
set REP=%3
set LS=%4
set PNAME=semi-%SLUG%
set SEEDV=0
if not "%LS%"=="none" (
  set PNAME=semi-%SLUG%-lora%LS%
  set SEEDV=%LS%
)
for %%X in (%AXES%) do (
  echo ---- export axis %%X ----
  python -u -W ignore -m made_research.made_staged.export_axis --dataset_name %DS% --protocol semi --semi_slug %SLUG% --semi_tag "%SEMI_TAG%" --semi_small %SEMI_SMALL% --lora_seed %LS% --rep %REP% --axes %%X 2>&1 | findstr /V /B %FILT%
)
echo ---- combine saved logits ----
python -u -W ignore -m made_research.made_staged.combine --dataset_name %DS% --protocol semi --protocol_name %PNAME% --seed %SEEDV% --rep %REP% --heads uniform,learnable --learnable_subsets init,d2 --subsets all,init,d2 2>&1 | findstr /V /B %FILT%
python -u -W ignore -m made_research.made_staged.semi_collect --datasets %SEMI_DATASETS% --tag "%SEMI_TAG%" --small %SEMI_SMALL%
goto :eof
