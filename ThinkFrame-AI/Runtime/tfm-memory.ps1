function TFM-Chat {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory=$true)]
        [string]$Question,

        [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')]
        [string]$Conversation = "default"
    )

    $folder = "E:\ThinkFrame-AI\Runtime\Memory"
    $file = "$folder\chat-$Conversation.jsonl"

    New-Item -ItemType Directory -Force -Path $folder |
        Out-Null

    $history = @()

    if (Test-Path -LiteralPath $file) {

        $turns = @(
            Get-Content -LiteralPath $file -Encoding UTF8 -Tail 3 |
                ForEach-Object {
                    $_ | ConvertFrom-Json -ErrorAction Stop
                }
        )

        foreach ($turn in $turns) {

            $user = [string]$turn.question
            $assistant = [string]$turn.answer

            $user = $user.Substring(
                0, [math]::Min(300, $user.Length)
            )

            $assistant = $assistant.Substring(
                0, [math]::Min(500, $assistant.Length)
            )

            $history += @(
                @{
                    role = "user"
                    content = $user
                },
                @{
                    role = "assistant"
                    content = $assistant
                }
            )
        }
    }

    Write-Host "Conversation: $Conversation" -ForegroundColor Cyan
    Write-Host "History messages: $($history.Count)"

    $chatWarnings = @()

    $answer = TFM-1.0 `
        -Question $Question `
        -ChatHistory $history `
        -WarningVariable chatWarnings `
        -ErrorAction Stop

    $answer = ($answer -join "`n").Trim()

    if ([string]::IsNullOrWhiteSpace($answer)) {
        throw "No response received."
    }

    if (-not $chatWarnings) {
        $record = @{
            timestamp = (Get-Date).ToString("o")
            question = $Question
            answer = $answer
        }

        $json = $record | ConvertTo-Json -Compress

        Add-Content -LiteralPath $file `
            -Value $json -Encoding UTF8

        Write-Host "Conversation saved." -ForegroundColor Green
    }
    else {
        Write-Warning "Incomplete response was not saved."
    }

    Write-Output $answer
}
