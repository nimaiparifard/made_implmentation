@echo off
setlocal EnableDelayedExpansion

REM =============================================================================
REM Staged MAD-E (same idea as made_large_graphs\run_diverge_large_tags.bat):
REM
REM   STAGE 1  EXPORT : made_research.made_staged.export_axis
REM            one PROCESS per (dataset, seed, rep, AXIS); inside it every member is trained ONE AT A TIME and its
REM            logits (+ GNN weights)  are saved to  artifacts\made_logits\<dataset>\<llm>_<protocol>_seed<seed>_rep<rep>\<axis>\
REM            members that are already up to date are skipped  ->  you can stop (Ctrl+C) and re-run any time
REM   STAGE 2  COMBINE: made_research.made_staged.combine
REM            loads ONLY the saved logits and combines them: uniform / uniform_screened / learnable / learnable_screened for
REM            all members, the init axis (= DIVERGE-1), each axis alone and leave-one-axis-out
REM            -> made_research\results\made_staged_results.csv
REM
REM Axes (pools), in this order (objective needs init first: distillation teacher):  init encoder view propagation input objective
REM Progress:  python made_research\made_staged\progress.py     (printed before/after every combination)
REM Do NOT run this at the same time as another GPU job (run_all_remaining.bat): jobs sharing the GPU slow each other down ~6x.
REM =============================================================================

cd /d "%~dp0..\.."
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set WANDB_DISABLED=true

REM ---------------------------- grid -------------------------------------------
REM dataset:seed (seed = LoRA / split seed that the embedding caches were made with)
if not defined COMBOS set COMBOS=cora:42 cora:43 cora:44 cora:45 citeseer:42 citeseer:43 citeseer:44 citeseer:45 pubmed:43 wikics:42
REM GNN repeats (only changes the GNN training seeds); 0 = the first one
if not defined REPS set REPS=0
if not defined LLM set LLM=llama_3.2_1B
REM supervised (60/20/20, seed-specific LoRA) or semi (public split, base arm)
if not defined PROTOCOL set PROTOCOL=supervised
if not defined AXES set AXES=init encoder view propagation input objective
REM heads of stage 2 and which subsets get the (expensive) learnable head
if not defined HEADS set HEADS=uniform,learnable
if not defined LEARNABLE_SUBSETS set LEARNABLE_SUBSETS=all,init
REM 1 = save GNN weights (_gnn.pt) next to the logits
if not defined SAVE_WEIGHTS set SAVE_WEIGHTS=1
REM 1 = retrain even if up-to-date members exist
if not defined OVERWRITE set OVERWRITE=0

set WFLAG=
if "%SAVE_WEIGHTS%"=="0" set WFLAG=--no_weights
set OFLAG=
if "%OVERWRITE%"=="1" set OFLAG=--overwrite
set FILT=/C:"Loaded GNN" /C:"[set_mgnn_cfg]" /C:"[OK] Loaded" /C:"Training Edge" /C:"====" /C:"Learning curves"

set N=0
for %%C in (%COMBOS%) do for %%R in (%REPS%) do set /a N+=1
set K=0
echo ###############  START %DATE% %TIME%  (%N% combinations)  ###############

for %%C in (%COMBOS%) do (
  for /f "tokens=1,2 delims=:" %%a in ("%%C") do (
    set DS=%%a
    set SEED=%%b
    for %%R in (%REPS%) do (
      set /a K+=1
      echo.
      echo ###############  [!K!/%N%]  !DS!  seed !SEED!  rep %%R  ###############
      REM ---- stage 1: one process per axis ----
      for %%X in (%AXES%) do (
        echo ---- export axis %%X ----
        python -u -m made_research.made_staged.export_axis --dataset_name !DS! --llm_name %LLM% --seed !SEED! --rep %%R --protocol %PROTOCOL% --axes %%X %WFLAG% %OFLAG% 2>&1 | findstr /V /B %FILT%
      )
      REM ---- stage 2: combine the saved logits ----
      echo ---- combine saved logits ----
      python -u -m made_research.made_staged.combine --dataset_name !DS! --llm_name %LLM% --seed !SEED! --rep %%R --protocol %PROTOCOL% --heads %HEADS% --learnable_subsets %LEARNABLE_SUBSETS% 2>&1 | findstr /V /B %FILT%
      python made_research\made_staged\progress.py --combos %COMBOS: =,% --reps %REPS: =,% --llm %LLM% --protocol %PROTOCOL%
    )
  )
)

echo.
echo ###############  DONE  %DATE% %TIME%  ###############
echo Logits + weights : artifacts\made_logits\
echo Results (CSV)    : made_research\results\made_staged_results.csv
if not defined NOPAUSE pause
endlocal
