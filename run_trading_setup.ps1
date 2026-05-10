param(
    [string]$Credentials = ".\kite_credentials.txt",
    [switch]$RefreshExistingData
)

$argsList = @(
    ".\trading_setup.py",
    "--credentials",
    $Credentials
)

if ($RefreshExistingData) {
    $argsList += "--refresh-existing-data"
}

python @argsList
