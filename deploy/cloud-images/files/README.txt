qix cloud image
===============

This machine starts the qix container at boot (systemd unit qix.service). Its settings come from
/etc/qix/qix.env: either cloud-init wrote that file from a #cloud-config user-data, or qix-firstboot wrote it
from plain KEY=value user-data. Only QIX_* and HF_* settings are read. At every boot qix-firstboot writes the
accepted settings, in plain KEY=value form, to /run/qix/qix.env; that is the file docker reads.

  QIX_MODEL       Hugging Face model id or local path (required)
  QIX_HOST        host IP address the port is published on (default 127.0.0.1)
  QIX_PORT        host port (default 8000)
  QIX_ARGS        extra engine flags
  HF_TOKEN        Hugging Face token, for gated models
  QIX_IMAGE       container image (default: the one pulled when this image was built, /etc/qix/image.env)

qix has no authentication. With QIX_HOST=127.0.0.1 (the default) reach it through an SSH tunnel:
  ssh -L 8000:127.0.0.1:8000 <user>@<address>    then    curl http://127.0.0.1:8000/health
With QIX_HOST=0.0.0.0 anyone who can reach the port can use it: allow only your own addresses in the cloud firewall.

Useful commands:
  journalctl -u qix-firstboot -u qix -u qix-ready     what happened at boot
  docker logs -f qix                                  the server log
  sudo systemctl restart qix-firstboot qix qix-ready  re-read the settings and restart
  sudo qix-firstboot doctor                           check the machine again
