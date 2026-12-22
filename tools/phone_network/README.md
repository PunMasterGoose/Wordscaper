# Phone Network Tools (experimental)

Independent, opt-in DNS filtering and a separate Wi-Fi transport experiment. The
existing USB Wordscaper command still works without changing its options, dependencies,
or network configuration. No phone settings, pairing records, or firewall rules are
changed by the Python programs automatically.

## 1. Test the DNS filter on the PC first

From the repository directory, in PowerShell:

```powershell
py -m pip install -r tools/phone_network/requirements.txt
py tools/phone_network/adblock.py serve
```

In a second terminal:

```powershell
py tools/phone_network/adblock.py check
py tools/phone_network/adblock.py status
```

The check must show NOERROR for example.com and NXDOMAIN for doubleclick.net
over both UDP and TCP. If this fails, leave your existing phone DNS/VPN untouched.
The default listener is loopback:10553, avoiding the mDNS/Bonjour port 5353.
This test does not change your Wi-Fi network. A phone configured to use the PC as
its DNS server still requires the standard DNS port 53 (see below).

## 2. Optional: use the filter from your iPhone

Only on a trusted home LAN. The PC can be on Ethernet if it is on the same LAN.
Keep your PC awake and the iPhone awake during discovery. Stop the loopback test.
For a previously paired iPhone with Wi-Fi device discovery enabled, run:

```powershell
py tools/phone_network/adblock.py serve --auto
```

The tool uses the existing pymobiledevice3 pairing records, discovers the phone
over Wi-Fi, and selects the PC's actual on-link private IPv4 via its route table.
It does not scan IP ranges or create new pairings, and rejects link-local
169.254.* addresses. Multiple eligible devices require numbered selection.
It listens on port 53, restricted to the selected phone and the PC itself.
In a second terminal:

```powershell
py tools/phone_network/adblock.py check --auto
py tools/phone_network/adblock.py status
```

The check uses the server's current local status; there is no address to type in
PowerShell. Both protocols must pass before testing the phone. If discovery
fails, check that both devices are on the same trusted LAN and that trusted Wi-Fi
pairing is enabled (see wireless transport experiment below). Discovery is not
guaranteed on every network. No firewall, DNS, pairing, or VPN settings are
modified automatically. The PC address printed by the listener is still needed
for the one-time manual Wi-Fi DNS configuration in iOS, below. If addresses
change, rediscover and check/update the DNS setting as needed; prefer DHCP
reservations on your own router.

Manual fallback: find your PC's private IPv4 with `ipconfig`, and the
iPhone's current IPv4 under Settings > Wi-Fi > your network's information button.
Substitute **your addresses** in these example commands:

```powershell
$pc = "192.168.1.20"
$phone = "192.168.1.30"
py tools/phone_network/adblock.py serve --bind $pc --client $phone --client $pc --port 53
```

The extra `--client $pc` permits a local self-check only. In a second terminal,
run `py tools/phone_network/adblock.py check --server $pc --port 53` (set `$pc`
there too). Do not proceed unless both protocols pass. Remove the PC client entry
if you don't need it for local testing.

Do not bind a public address or forward port 53 through your router. On Windows,
if the firewall blocks inbound traffic, add narrow rules in an elevated PowerShell
on the trusted Private network only. Do not allow an entire application through
the public firewall. With the automatic LAN listener already running, these
commands obtain its two addresses locally from status instead of requiring typing
them. Inspect the output before approving the firewall commands:

```powershell
$s = py tools/phone_network/adblock.py status | ConvertFrom-Json
if (-not $s.running -or $s.port -ne 53 -or $s.transport -ne "local") {
    throw "Start the automatic LAN listener on port 53 first."
}
$pc = $s.bind
$phones = @($s.clients | Where-Object { $_ -ne $pc })
if ($phones.Count -ne 1) { throw "Expected exactly one selected phone." }
$phone = $phones[0]
Write-Host "PC: $pc  Selected phone: $phone"
```

Only if the addresses and network are correct and the firewall rule is needed,
use the following two commands. For manual setup substitute the addresses
instead.

```powershell
New-NetFirewallRule -DisplayName "Phone Network DNS UDP" -Direction Inbound -Action Allow -Protocol UDP -LocalPort 53 -LocalAddress $pc -RemoteAddress $phone -Profile Private
New-NetFirewallRule -DisplayName "Phone Network DNS TCP" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 53 -LocalAddress $pc -RemoteAddress $phone -Profile Private
```

Record your current iPhone DNS settings. For this test temporarily disconnect any
other ad-blocking VPN/DNS profile (restore it afterward); overlapping VPNs or
encrypted DNS settings may bypass the new resolver. Leave the Wi-Fi setting that
fixed your existing blocker as it was. In Settings > Wi-Fi > information button
next to the connected network > Configure DNS > Manual, enter **only** the PC IPv4
as the DNS server, then Save. Do not enter a second public DNS resolver: the phone
could use it and bypass the filter.

Open a normal site and test actual apps. Run `status` on the PC to confirm counters
are moving. A phone using a different resolver will not produce counters. DNS
caching can delay observed changes; empty counts are not proof that an app has no ads.

**Before stopping the PC service**, restore Configure DNS to Automatic (or restore
your exact previous entries) and reconnect your previous VPN if desired. Otherwise
your iPhone may lose name resolution. Remove firewall rules when no longer needed:

```powershell
Remove-NetFirewallRule -DisplayName "Phone Network DNS UDP"
Remove-NetFirewallRule -DisplayName "Phone Network DNS TCP"
```

## Controls (in another terminal)

```powershell
py tools/phone_network/adblock.py status
py tools/phone_network/adblock.py off
py tools/phone_network/adblock.py on
py tools/phone_network/adblock.py pause --seconds 120
py tools/phone_network/adblock.py reload
```

Off continues forwarding DNS so normal connectivity remains available. A temporary
pause re-enables automatically after the requested duration. Counters are aggregate
only, and reset on restart. `counts_by_source` separates traffic originating from
the bound PC address (`pc`), the automatically selected iOS device (`phone`),
and manually authorized other addresses (`remote`). These are source-address
categories, not app identities. No domain or per-request history is recorded.
`forwarded` counts upstream requests and `cache_hits`
counts cached responses. A bounded, memory-only cache respects the upstream
record TTL, expires after at most five minutes, and never caches blocked/error
responses. `--cache-size 0` disables it. Status may be up to one second behind. Restart defaults
to on unless `--start-off` is supplied. Run one server at a time; separate instances
require separate `--state-dir` values specified before the subcommand.

## Windows dashboard and system tray (optional)

The dashboard uses the same listener and local status/control files as the CLI.
It does not install a service, change DNS/firewall rules, install VPNs, or modify
the Wordscaper gameplay process. Install the optional UI dependencies yourself
if you want the tray:

```powershell
py -m pip install -r tools/phone_network/requirements-gui.txt
py tools/phone_network/dashboard.py
```

After the first launch you can double-click `tools\phone_network\PhoneNetwork.bat`.
The Tk dashboard works without the tray dependency, although the window then
cannot hide to the tray. If the batch launcher opens nothing, use the PowerShell
command to see the error.

- If a compatible CLI listener is already running, the dashboard attaches to
  its status; no restart is necessary to see counters or toggle filtering.
  An older listener cannot be stopped by the dashboard; restore phone DNS and
  use Ctrl+C in the original terminal instead.
- Start a new listener by choosing LAN or Tailscale, selecting the managed list,
  and clicking Start listener. The selected device must be discovered and
  reauthenticated against its stable local identity before binding. If the
  managed list has not been downloaded yet, use Update list first.
- The dashboard shows live aggregate counts for the phone, the PC test traffic,
  active rule count, refresh status and the DNS address. No query log is stored.
  Test DNS checks UDP and TCP; Pause 2 min and Turn filtering on/off leave
  normal forwarding available.
- Close the window to hide it in the Windows notification area. Even Close
  dashboard only leaves the independent DNS listener running. Stop listener
  explicitly requests confirmation that all dependent devices' prior DNS
  settings have been restored. A CLI equivalent is
  `py tools/phone_network/adblock.py stop --dns-restored`. The listener uses
  a per-state-directory lock and an instance-specific stop request to avoid
  stopping a replacement server or opening duplicate listeners.
- Launch dashboard at sign-in is an explicit current-user Windows Run registry
  entry, not a service or an administrator task. You can uncheck it to remove
  the entry. Start last verified listener at sign-in is a separate opt-in;
  it only starts the previously selected paired device at the same PC address.
  No discovery result can silently select a different device. Leave both
  boxes unchecked until the on-demand listener is reliable.

### Automatic reconnection

The dashboard can enable `--reconnect` for a new auto-discovered listener.
Every two minutes, the server re-verifies the selected device using existing
trust records (or stable Tailscale identity), without starting a screen stream.
If the **phone** address changes but the PC address stays the same, it replaces
the old authorized IP on both DNS protocols. It never adds a subnet-wide rule.
If discovery is temporarily unavailable, it retains the previous IP permission
and reports the problem rather than dropping phone connectivity. If the
**PC** address changes, the dashboard warns and reports the new address; the
phone still needs its DNS setting updated manually. The listener cannot
automatically change iOS DNS settings or Windows firewall rules. If a firewall
rule was limited to the old phone address, update it manually after confirming
the new one.

While the dashboard is running and auto-reconnect is enabled, an unexpectedly
exiting dashboard-owned listener is retried at most twice (after 30 and 60
seconds), using the same saved device and PC address. A deliberate clean stop
is not restarted. Closing the dashboard ends dashboard-owned restart monitoring
but not the listener's own phone re-verification or list refresh.

The address-based authorization is not per-query authentication; DHCP
reservations are still recommended for a trusted LAN. The Windows tray,
sign-in behavior, network address changes and cellular transport require
physical-device testing. Headless automated tests cover the core command,
locking, lifecycle, startup command and reconnection logic.

### Cellular connection

Choose Tailscale in the dashboard instead of LAN when Tailscale is already
installed and connected on both devices. Start and test the DNS listener first.
Follow the private VPN setup section below for any Tailscale DNS changes.
The application will not log you in, install Tailscale, change the tailnet's
DNS or start a VPN session by itself.

## Optional: maintained ad-and-tracker blocklist

The default seven built-in rules remain unchanged. To opt into
[HaGeZi Multi LIGHT](https://github.com/hagezi/dns-blocklists#light), a
conservative list of ads, trackers, telemetry and some malicious domains, use:

```powershell
py tools/phone_network/adblock.py update-list
```

This downloads the provider's domain-only wildcard list from its fixed
GitHub HTTPS URL into the selected state directory (`$HOME\.phone-network\hagezi-light.txt`
by default). It rejects redirects, oversized, truncated and malformed files,
unexpected list format/count, and entries blocking protected connectivity domains.
The published count changes over time; on Dec 20, 2026 the verified file had
92,088 domains. Download or validation failures retain the previous file.
Only the list is downloaded; no browsing data is sent to its publisher.

For the first activation, restore previous DNS on the phone, stop the old
listener, then restart with the managed list explicitly enabled:

```powershell
py tools/phone_network/adblock.py serve --auto --managed-list
```

In another terminal:

```powershell
py tools/phone_network/adblock.py check --auto
py tools/phone_network/adblock.py check --auto --blocked-domain applovin.com
py tools/phone_network/adblock.py status
```

The second check exercises a mobile advertising domain present in the verified
list version; future upstream list contents may differ. Check normal connectivity
before reapplying the displayed DNS address on the phone. If the list causes
problems, use `off` or `pause --seconds 120` to restore unfiltered forwarding,
or restart without `--managed-list` after restoring phone DNS first.

Managed mode refreshes the list every 24 hours while the listener runs, taking
the age of the saved file into account on startup. Change the interval with
`--refresh-hours 8` or disable automatic refresh with `--refresh-hours 0`.
A failed automatic refresh keeps serving the active rules and retries later.
Run `update-list` at any time for a manual refresh: when a managed listener is
running, it reloads automatically without restarting DNS. Status shows the
active provider version, count and last automatic refresh outcome. Unmanaged
listeners are never silently switched to a managed list. Download and refresh
are opt-in, and no lists, settings or scheduled tasks are installed by default.

### Custom rules and allowlists

Provide additional locally reviewed domain/hosts files if needed. Example rules
are one domain per line, without a scheme or URL path. An allowlist uses the same
format and overrides built-in, custom and managed parent blocks.

```powershell
py tools/phone_network/adblock.py serve --auto --managed-list --blocklist .\blocklist.txt --allowlist .\allowlist.txt
```

Custom lists are never downloaded automatically. Edit the configured local files, then run
`reload` in a second terminal. Successful reloads replace both lists together
and clear the cache; malformed or missing files leave the previous rules in
place. Reload does not restart DNS or change its on/off/pause mode. If you need
to change which file paths the server uses, restart (use the rollback instructions
first). Start with a small list and allowlist any
necessary legitimate domains. The tool does not break TLS, install root CAs,
intercept HTTPS content or log queried names. It forwards allowed queries to
Cloudflare's public DNS over verified HTTPS; that resolver receives those requests.
The phone-to-PC DNS hop is unencrypted on the LAN. This is not a VPN, and does not
filter cellular traffic or Wi-Fi networks other than the configured one unless
you explicitly configure the private VPN transport described below. Apps that
use hard-coded IPs or their own encrypted DNS can bypass it. Ads served from the
same domain as gameplay cannot generally be separated by DNS. Rewarded ads might
stop working. This is an early prototype, not guaranteed to block every app's ads.

## Optional: private VPN access over Wi-Fi or cellular (experimental)

This is a transport for **our own DNS filter**, not a new iOS VPN app. Tailscale
provides the encrypted connection between your selected devices; the PC still
runs the same DNS policy. It requires an existing, trusted Tailscale network
(tailnet) and the Tailscale app on both devices. Nothing is installed or configured
by the Python program. The iPhone generally cannot use Luna VPN and Tailscale
simultaneously. Keep the working setup until you are ready to test.

1. First pass the loopback checks above. If you opt in to Tailscale and already
   have both devices connected, use `py tools/phone_network/adblock.py serve --auto --tailnet`
   and `py tools/phone_network/adblock.py check --auto` in a second terminal.
   This uses the local Tailscale CLI's device inventory and selects online iOS
   peers with the same authenticated account, excluding shared and tagged peers.
   Tailscale reports iOS devices, not necessarily iPhones, so verify the selected
   device. Multiple candidates require selection. The CLI must be installed.
   Alternatively, for manual setup, find the PC
   IPv4 with `tailscale ip -4` and the phone's own Tailscale IPv4 in its app.
   Use only the addresses belonging to your two devices. No router port forwarding.
2. Run the filter on the verified Tailscale adapter (examples, substitute yours):

```powershell
$pc = "100.90.10.20"
$phone = "100.90.10.21"
py tools/phone_network/adblock.py serve --tailnet --bind $pc --client $phone --client $pc --port 53
```

   If Windows blocks inbound DNS, add narrow port 53 UDP/TCP rules restricted to
   those exact Tailscale IPs on the trusted network/adapter, only if needed. Do
   not open public interfaces or broad inbound ports. The application also
   restricts every query to the specified client IPs and rejects non-Tailscale
   bind addresses in this mode. It verifies the local address using the read-only
   `tailscale ip -4` command (CLI must be on PATH).
3. In a second terminal, set `$pc` to the same address and run:

```powershell
py tools/phone_network/adblock.py check --tailnet --server $pc --port 53
```

4. Only after the local checks pass, validate remote DNS reachability with a
   trusted test client on the tailnet. Use a dedicated test tailnet with only the
   intended devices where possible. In Tailscale DNS settings, restricted
   nameservers for `example.com` and `doubleclick.net` allow a small test before
   routing all DNS. Keep a record of the previous DNS settings. Confirm that
   normal queries work and the filter counters change from the phone while on
   Wi-Fi, then with Wi-Fi off. Don't change the iPhone's Wi-Fi DNS for this route.
5. For device-wide DNS filtering, the Tailscale admin can set the PC's tailnet
   IPv4 as a global nameserver and enable Override DNS servers. **This is a
   tailnet-wide setting**, not just an iPhone switch. Do not enable it on a
   shared tailnet without checking every affected device and its access grants.
   Any device that uses it must be authorized by network policy, the Windows
   firewall and our explicit client list. No exit node is needed. A sleeping PC,
   disconnected VPN or unavailable resolver can break name resolution. The
   server must stay awake while clients depend on it.
6. Roll back the restricted/global nameserver and override changes in the
   Tailscale admin console **before** stopping the filter; then reconnect your
   previous VPN if desired. Remove any firewall rules added for this experiment.

This is not verified on a physical Windows/iPhone pair yet. The DNS cache and
filter remain independent of Wordscaper. DNS-level blocking cannot separate ads
served by the same hostname as legitimate content, and applications with their
own encrypted DNS can bypass it. Do not use ad blocking to claim rewards for ads
that weren't viewed.

Transport references:
- https://tailscale.com/docs/reference/dns-in-tailscale
- https://tailscale.com/docs/reference/faq/other-vpns

## 3. Read-only wireless transport experiment

Do not change the known-working pymobiledevice3 installation just to test Wi-Fi.
The confirmed current library source (11.78.1) accepts explicit
`UserspaceRsdTunnel(remotepairing=True)`; older releases may not. Check your
installed version with `py -m pip show pymobiledevice3`. For an incompatible
version, create a separate Python environment before testing changes.

Stop Wordscaper and any other native mirror. While your own iPhone is connected
by USB, unlocked, trusted, and Developer Mode is enabled, check available commands:

```powershell
py -m pymobiledevice3 lockdown remotepairing --help
py -m pymobiledevice3 lockdown wifi-connections --help
```

If supported, explicitly create the trusted RemotePairing record and enable
network connections:

```powershell
py -m pymobiledevice3 lockdown remotepairing --pair
py -m pymobiledevice3 lockdown wifi-connections on
py -m pymobiledevice3 usbmux list
```

Use the identifier from your own phone locally; do not post pairing records or
device IDs. Disconnect USB, leave the phone awake and unlocked with Wi-Fi on, and
verify that the PC and phone are on the same private network.

```powershell
py -m pymobiledevice3 bonjour remotepairing
py tools/phone_network/wifi_probe.py --udid YOUR_PAIRED_ID
```

If the probe succeeds, the trusted wireless tunnel is reachable without USB.
It does not send input or capture the display. Only then test the experimental
Wordscaper mode. Use an actual local dictionary path:

```powershell
py -m wordscaper.cli ios --transport wifi --udid YOUR_PAIRED_ID --dictionary data/enable1.txt --max-words 1
```

Observe the preview and swipe/verification timing before using `--max-words 0`.
Wi-Fi loss may require reconnecting. If discovery fails, check client isolation
and Bonjour/mDNS on the trusted LAN; some Windows Apple device services do not
expose network devices. Don't disable the firewall, expose ports publicly, or
remove the working USB pairing.

The standard USB command remains the default and does not change its pairing
behavior. The Wi-Fi mode explicitly selects an already-paired phone and does not
automatically pair with new devices. To undo the classic lockdown Wi-Fi connection
setting, reconnect USB and run `py -m pymobiledevice3 lockdown wifi-connections off`.
That is separate from removing a RemotePairing record; manage trust through the
normal device/tool settings.

## 4. Multiple apps and separate instances

The present iPhone transport streams the active display and delivers touches
to the active UI. Wireless changes the connection, not iOS app lifecycle or
the display that receives input. An app that is backgrounded is normally
suspended. Its UI is not a second independent screen or touch target.
Apple's Mac iPhone Mirroring also uses a locked iPhone, not a second
independent user session.

The practical next milestone is separate physical phones, one process and unique
local video port per device. The DNS service already supports repeated `--client`
arguments for individually selected devices. Independent hotkeys and diagnostic
directories will be needed before calling multiple Wordscaper workers production-ready.
The wireless transport and the DNS filter can run independently on the same PC.

## References

- https://github.com/doronz88/pymobiledevice3/blob/master/docs/guides/ios17-tunnels.md
- https://github.com/doronz88/pymobiledevice3/blob/master/misc/RemoteXPC.md
- https://developer.apple.com/documentation/uikit/preparing-your-ui-to-run-in-the-background
- https://support.apple.com/en-us/120421
- https://support.apple.com/guide/iphone/manage-wi-fi-settings-iphw5gjwl8k2/ios
- https://developers.cloudflare.com/1.1.1.1/encryption/dns-over-https/make-api-requests/
- https://learn.microsoft.com/powershell/module/netsecurity/new-netfirewallrule

## Local tests

```powershell
py -m unittest discover -s tools/phone_network -v
py -m pytest tests/test_wifi_transport.py -q
```

DNS tests use a mocked external upstream and real local UDP/TCP sockets. Auto
discovery tests use simulated pairings, network routes and Tailscale status.
The wireless option tests exercise explicit transport selection and compatibility
checks. A live iPhone/Windows test is still required.

## Share DNS with puzzle bots (opt-in)

Open the Phone Network dashboard in the updated Wordscaper checkout:

```powershell
py tools/phone_network/dashboard.py
```

For a separate Tailscale configuration, open the dashboard using its existing
`--state-dir "$HOME/.phone-network-tailnet"`. Select the desired trusted
transport, start the listener once, and use **Test DNS**. Set the phone's DNS
using the existing setup instructions, then verify that the phone request
counters increase. Only after that, enable **Start DNS with puzzle bots**.

The checkbox registers one shared configuration for your Windows user.
Launch Wordscaper, Word Search Explorer, or Word Association Assistant
normally. When integration is enabled, their live entry points reuse a
matching listener or start the saved listener if it is offline. They test
UDP/TCP DNS, and refuse to proceed on a failed preflight. Concurrent bot
startups serialize; the existing listener lock also prevents duplicate servers.
An already-running paused/off filter is not silently re-enabled by ordinary
bot startup. Wordscaper's explicit `--autolaunch` / `--autostart` / `--standby`
mode instead sends `--enable-filter` to the registered `bot_start.py`. It enables
filtering if necessary and waits for the live status to confirm the change,
then checks DNS over UDP and TCP. Custom allow rules remain unchanged; their
presence limits the check to connectivity. If filtering or the check fails,
game launch is blocked. Starting a new listener uses its normal saved startup
configuration (filter enabled).
Stopping a bot never stops DNS. No phone DNS, firewall, VPN, or pairing
settings are changed by the integration.

A successful PC check confirms local resolver reachability, not that the phone
is currently routing DNS through it. Recheck the **iPhone DNS requests**
counters in the dashboard. Tailscale/remote connectivity still requires an
independent phone-side test. An offline PC cannot serve DNS.

Uncheck **Start DNS with puzzle bots** to disable only the integration.
Use `--no-phone-network` on the live bot command to bypass its preflight for a
single launch, only after verifying the phone has working DNS independently.
If the Wordscaper checkout is moved, reopen its dashboard and enable the
checkbox again. Restore previous phone DNS before stopping the listener.
