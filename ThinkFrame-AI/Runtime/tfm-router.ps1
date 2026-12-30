function TFM-1.0 {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory=$true)]
        [string]$Question,

        [string]$Image,
        [object[]]$ChatHistory = @()
    )

    $baseUrl = "http://127.0.0.1:11434"

    $complex = (
        $Question -match "compare|complex|detailed|reason|solve|calculate|evaluate|analyze|debug|prove|derive|optimize" -or
        $Question.Length -gt 500
    )

    if ($Image) {
        if (-not (Test-Path -LiteralPath $Image -PathType Leaf)) {
            throw "Image file not found: $Image"
        }

        if ($complex) {
            $model = "qwen3-vl:8b-thinking"
        }
        else {
            $model = "qwen3-vl:4b-instruct"
        }

        $context = 4096
    }
    else {
        $model = "tfm-8b:latest"
        $context = 2048

        if ($complex) {
            $context = 4096
        }
    }

    $message = @{
        role = "user"
        content = $Question
    }

    if ($Image) {
        $imagePath = (Resolve-Path -LiteralPath $Image).Path

        if ((Get-Item -LiteralPath $imagePath).Length -gt 10MB) {
            throw "Image exceeds the 10 MB limit."
        }

        $message.images = @(
            [Convert]::ToBase64String(
                [System.IO.File]::ReadAllBytes($imagePath)
            )
        )
    }

    $body = @{
        model = $model
        messages = @(
            @{
                role = "system"
                content = "You are TFM-1.0, developed for ThinkFrame AI. Provide accurate, clear and useful final answers."
            },
            $message
        )
        stream = $false
        keep_alive = "1m"
        options = @{
            num_ctx = $context
            num_predict = 1024
            temperature = 0.4
        }
    }

    if ($ChatHistory.Count -gt 0) {
        $body.messages = @($body.messages[0]) + @($ChatHistory) + @($message)
        $body.options.num_ctx = 4096
    }

    if (-not $complex) {
        $body.options.num_predict = 512
    }

    try {
        $info = Invoke-RestMethod `
            -Uri "$baseUrl/api/show" `
            -Method Post `
            -ContentType "application/json" `
            -Body (@{model=$model} | ConvertTo-Json) `
            -TimeoutSec 30 `
            -ErrorAction Stop

        if ($info.capabilities -contains "thinking") {
            $body.think = [bool]$complex
        }

        Write-Host "`nTFM-1.0" -ForegroundColor Cyan
        Write-Verbose "Selected engine: $model"
        Write-Host "Processing..." -ForegroundColor DarkGray

        $json = $body | ConvertTo-Json -Depth 10

        $result = Invoke-RestMethod `
            -Uri "$baseUrl/api/chat" `
            -Method Post `
            -ContentType "application/json; charset=utf-8" `
            -Body ([System.Text.Encoding]::UTF8.GetBytes($json)) `
            -TimeoutSec 600 `
            -ErrorAction Stop

        $answer = [string]$result.message.content
        $answer = $answer -replace '(?is)<think>.*?</think>', ''
        $answer = $answer -replace '(?is)<think>.*$', ''

        if ([string]::IsNullOrWhiteSpace($answer)) {
            Write-Warning "No final answer was generated."
        }
        else {
            Write-Output $answer.Trim()
        }

        if ($result.done_reason -eq "length") {
            Write-Warning "Response reached the token limit."
        }

        if ($result.eval_duration -gt 0) {
            $speed = [math]::Round(
                $result.eval_count / ($result.eval_duration / 1e9), 2
            )

            Write-Host "`nGeneration speed: $speed tokens/s" `
                -ForegroundColor DarkGray
        }

        Write-Verbose "Actual engine: $($result.model)"
    }
    catch {
        Write-Error "TFM-1.0 request failed: $($_.Exception.Message)"
    }
}

