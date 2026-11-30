$ErrorActionPreference = "Stop"

# Set temp directories to G: drive to avoid C: drive space limits
$env:TMP="g:\downloads\idd-detection\pip_temp"
$env:TEMP="g:\downloads\idd-detection\pip_temp"

Write-Host "Starting full training in the background..."

# Run the training command in a detached process
$proc = Start-Process -FilePath "g:\downloads\idd-detection\venv\Scripts\yolo.exe" `
    -ArgumentList "detect","train","data=g:\downloads\idd-detection\idd_yolo\data.yaml","model=yolo11s.pt","imgsz=640","epochs=80","patience=20","batch=-1","device=0","name=idd_auto_v2" `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "g:\downloads\idd-detection\training_full_stdout.txt" `
    -RedirectStandardError "g:\downloads\idd-detection\training_full_stderr.txt"

# Save the PID for the stop script
$proc.Id | Out-File "g:\downloads\idd-detection\training.pid" -Encoding ASCII

Write-Host "Training started with PID $($proc.Id)!"
Write-Host "Standard Output is being logged to: training_full_stdout.txt"
Write-Host "Standard Error is being logged to: training_full_stderr.txt"
