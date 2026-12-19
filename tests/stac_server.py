"""A tiny local STAC API + static file server for the streaming tests (and for trying things out).

    python tests/stac_server.py [port]        # serves tests/data/stac

* POST or GET /v1/search: returns the test item (and a second copy of it, shifted one day, to test
  paging and best-per-day), one item per page, with "next" links (POST with a body for POST
  searches, GET with a token in the URL for GET searches, as Earth Search does).
* GET /v1/collections/<c>/items/<id>: the item.
* GET anything else: files of tests/data/stac, with HTTP Range support (206 responses).
Asset hrefs of the served items are absolute http URLs of this server.
"""

import copy
import json
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stac")


def make_items(base):
    with open(os.path.join(ROOT, "item.json")) as f:
        item = json.load(f)
    for a in item["assets"].values():
        if not a["href"].startswith("http"):
            a["href"] = f"{base}/{a['href']}"
    first = copy.deepcopy(item)
    first["links"] = [{"rel": "self", "href": f"{base}/v1/collections/sentinel-2-c1-l2a/items/{item['id']}"}]
    out = [first]
    for day, cloud in (("24", 55.0), ("25", 10.0)):
        it = copy.deepcopy(item)
        it["id"] = item["id"].replace("20230823", f"202308{day}")
        it["properties"]["datetime"] = item["properties"]["datetime"].replace("2023-08-23", f"2023-08-{day}")
        it["properties"]["eo:cloud_cover"] = cloud
        it["links"] = [{"rel": "self", "href": f"{base}/v1/collections/sentinel-2-c1-l2a/items/{it['id']}"}]
        out.append(it)
    return out


def search_page(base, query, page):
    """One page of results, and the next link (POST with body after page 0, then GET)."""
    items = make_items(base)
    maxc = query.get("query", {}).get("eo:cloud_cover", {}).get("lte")
    if maxc is not None:
        items = [i for i in items if i["properties"]["eo:cloud_cover"] <= maxc]
    out = {"type": "FeatureCollection", "features": items[page : page + 1], "links": []}
    if page + 1 < len(items):
        if page == 0:
            out["links"].append({"rel": "next", "href": f"{base}/v1/search", "method": "POST", "body": {**query, "next": str(page + 1)}})
        else:
            q = urllib.parse.urlencode({"collections": ",".join(query.get("collections", [])), "query": json.dumps(query.get("query", {})), "next": page + 1})
            out["links"].append({"rel": "next", "href": f"{base}/v1/search?{q}", "method": "GET", "type": "application/geo+json"})
    return out


class Handler(BaseHTTPRequestHandler):
    requests = []  # (method, path, range) of every request, for the tests

    def log_message(self, *a):
        pass

    def base(self):
        return f"http://{self.server.server_address[0]}:{self.server.server_address[1]}"

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/geo+json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        Handler.requests.append(("POST", self.path, None))
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.rstrip("/") != "/v1/search":
            return self.send_json({"code": "NotFound"}, 404)
        self.send_json(search_page(self.base(), body, int(body.get("next", 0))))

    def do_GET(self):
        Handler.requests.append(("GET", self.path, self.headers.get("Range")))
        if self.path.startswith("/v1/search"):
            q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
            query = {"collections": q.get("collections", "").split(","), "query": json.loads(q.get("query", "{}"))}
            return self.send_json(search_page(self.base(), query, int(q.get("next", 0))))
        if self.path.startswith("/v1/collections/"):
            iid = self.path.rsplit("/", 1)[-1]
            for it in make_items(self.base()):
                if it["id"] == iid:
                    return self.send_json(it)
            return self.send_json({"code": "NotFound"}, 404)
        path = os.path.normpath(os.path.join(ROOT, self.path.lstrip("/")))
        if not path.startswith(ROOT) or not os.path.isfile(path):
            self.send_response(404)
            self.end_headers()
            return
        data = open(path, "rb").read()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, b = rng[6:].split("-")
            a, b = int(a), min(int(b), len(data) - 1)
            part = data[a : b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        else:
            part = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)


def start(port=0):
    """Starts the server in a thread; returns (server, base_url)."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


if __name__ == "__main__":
    srv, url = start(int(sys.argv[1]) if len(sys.argv) > 1 else 8099)
    print(f"STAC API at {url}/v1  (Ctrl-C to stop)")
    threading.Event().wait()
