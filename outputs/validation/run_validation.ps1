Set-Location "C:\Users\ushba\Documents\Projects\Deep Learning\dl-project"
$py = ".\.venv\Scripts\python.exe"
"started $(Get-Date)" | Out-File outputs/validation/status.txt
& $py -W ignore scripts/validate_mcmc.py calibration --n 200 *> outputs/validation/calibration.log
"calibration finished $(Get-Date), exit $LASTEXITCODE" | Out-File -Append outputs/validation/status.txt
& $py -W ignore scripts/validate_mcmc.py agreement --n 12 --n-dynesty 4 *> outputs/validation/agreement.log
"agreement finished $(Get-Date), exit $LASTEXITCODE" | Out-File -Append outputs/validation/status.txt
