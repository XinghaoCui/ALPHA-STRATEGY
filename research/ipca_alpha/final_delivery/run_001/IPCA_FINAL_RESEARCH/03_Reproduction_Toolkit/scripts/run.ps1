param([Parameter(Mandatory=$true)][string]$Command,
      [string]$Python="python",
      [Parameter(ValueFromRemainingArguments=$true)][string[]]$Extra)
& $Python -B (Join-Path $PSScriptRoot "reproduce.py") $Command @Extra
exit $LASTEXITCODE
