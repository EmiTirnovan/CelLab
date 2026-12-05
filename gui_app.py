"""
Interfața grafică CelLab.

Pornire:
    python3 gui_app.py            # deschide http://127.0.0.1:8765 în browser
    python3 gui_app.py --port 9000 --no-browser

Totul rulează local (server HTTP din biblioteca standard + pagină web),
fără dependențe externe și fără apeluri către servicii online.
"""

import argparse
import threading
import webbrowser

from cellab.gui.server import make_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Interfața grafică CelLab")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="nu deschide automat browserul")
    args = parser.parse_args()

    # Dacă portul e ocupat (ex. o altă instanță deja pornită), încercăm următoarele
    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = make_server(port)
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"Nu am găsit niciun port liber între {args.port} și {args.port + 19}.")
    if port != args.port:
        print(f"Portul {args.port} este ocupat — folosesc portul {port}.")
    url = f"http://127.0.0.1:{port}/"
    print(f"CelLab GUI rulează la {url}  (Ctrl+C pentru oprire)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nOprit.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
