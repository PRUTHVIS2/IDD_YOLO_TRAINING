$pid_file = "g:\downloads\idd-detection\training.pid"
if (Test-Path $pid_file) {
    $target_pid = Get-Content $pid_file
    Write-Host "Killing PID $target_pid and its children..."
    taskkill /F /PID $target_pid /T
    Remove-Item $pid_file
} else {
    Write-Host "No training.pid found."
}
