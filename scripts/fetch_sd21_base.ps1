# Resumable background download of the SD 2.1 base UNet/VAE (fp16) that OSDFace builds on.
# Hugging Face is slow from this network, so this retries and resumes until curl reports a complete file.
$base = "https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/main"
$dst = "C:\ATMCCTV\models\recon\sd21-base"
$files = @(
    @{ rel = "vae/diffusion_pytorch_model.fp16.safetensors"; min = 167000000 },
    @{ rel = "unet/diffusion_pytorch_model.fp16.safetensors"; min = 1731000000 }
)
foreach ($f in $files) {
    $out = Join-Path $dst ($f.rel -replace "/", "\")
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    $done = Join-Path $dst ("{0}.complete" -f ($f.rel -replace "/", "_"))
    for ($i = 0; ($i -lt 1000) -and -not (Test-Path $done); $i++) {
        curl.exe -sL -C - --connect-timeout 30 --speed-limit 1000 --speed-time 60 -o $out "$base/$($f.rel)"
        $code = $LASTEXITCODE
        if ((Test-Path $out) -and ((Get-Item $out).Length -ge $f.min) -and ($code -eq 0 -or $code -eq 33)) {
            New-Item -ItemType File $done | Out-Null
        } else { Start-Sleep 3 }
    }
    "$(Get-Date -Format s) $($f.rel) $((Get-Item $out).Length)" | Add-Content "$dst\download.log"
}
