"""Detect public-source policy changes without applying them automatically."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx


POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"
SNAPSHOT_DIR = POLICY_DIR.parent / "policy_snapshots"
UPDATE_DIR = POLICY_DIR.parent / "policy_updates"
USER_AGENT = "AirRefundAI-PolicyMonitor/1.0"


class VisibleTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self._hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._hidden_depth += 1
            return
        if tag in ("br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "td", "th"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._hidden_depth:
            self._hidden_depth -= 1
            return
        if tag in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "td", "th"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._hidden_depth:
            self.parts.append(data)


@dataclass(frozen=True)
class SourceReport:
    policy_file: str
    source: str
    url: str
    authority: str
    status: str
    sha256: str = ""
    message: str = ""


def read_source_metadata(path: Path) -> dict[str, str]:
    head = path.read_text(encoding="utf-8").split("## ", 1)[0]
    return dict(
        line.split(": ", 1)
        for line in (item.strip() for item in head.splitlines())
        if ": " in line
    )


def visible_text(html: str) -> str:
    parser = VisibleTextParser()
    parser.feed(html)
    text = re.sub(r"<[^>]+>", " ", "\n".join(parser.parts))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def robots_allow(url: str, timeout: float = 30) -> tuple[bool, str]:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    robots = RobotFileParser(robots_url)
    try:
        robots.read()
    except Exception as error:
        return False, f"Could not read robots.txt: {type(error).__name__}"
    if robots.can_fetch(USER_AGENT, url):
        return True, robots_url
    return False, f"robots.txt disallows {USER_AGENT} from {url}"


def check_updates(
    policy_dir: Path = POLICY_DIR,
    snapshot_dir: Path = SNAPSHOT_DIR,
    update_dir: Path = UPDATE_DIR,
    fetcher=None,
    robots_checker=None,
) -> list[SourceReport]:
    fetcher = fetcher or (
        lambda url: httpx.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=30,
            follow_redirects=True,
        )
    )
    robots_checker = robots_checker or robots_allow
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    update_dir.mkdir(parents=True, exist_ok=True)
    reports = []

    for path in sorted(policy_dir.glob("*.md")):
        metadata = read_source_metadata(path)
        url = metadata["url"]
        allowed, robots_message = robots_checker(url)
        if not allowed:
            reports.append(SourceReport(
                policy_file=path.name,
                source=metadata["source"],
                url=url,
                authority=metadata["authority"],
                status="blocked",
                message=robots_message,
            ))
            continue

        try:
            response = fetcher(url)
            response.raise_for_status()
            content = visible_text(response.text)
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        except Exception as error:
            reports.append(SourceReport(
                policy_file=path.name,
                source=metadata["source"],
                url=url,
                authority=metadata["authority"],
                status="error",
                message=f"{type(error).__name__}: {error}",
            ))
            continue

        snapshot_path = snapshot_dir / f"{path.stem}.txt"
        old_digest_path = snapshot_dir / f"{path.stem}.sha256"
        old_digest = old_digest_path.read_text(encoding="utf-8").strip() if old_digest_path.exists() else ""

        if not old_digest:
            snapshot_path.write_text(content, encoding="utf-8")
            old_digest_path.write_text(digest + "\n", encoding="utf-8")
            status, message = "baseline", "Baseline snapshot created; no policy text was changed."
        elif old_digest != digest:
            candidate_path = update_dir / f"{path.stem}.changed.txt"
            candidate_path.write_text(content, encoding="utf-8")
            status, message = "changed", f"Source changed; candidate saved at {candidate_path.as_posix()}."
        else:
            status, message = "unchanged", "Source text matches the last approved snapshot."

        reports.append(SourceReport(
            policy_file=path.name,
            source=metadata["source"],
            url=url,
            authority=metadata["authority"],
            status=status,
            sha256=digest,
            message=message,
        ))

    return reports


def main():
    parser = argparse.ArgumentParser(description="Check official policy pages for source-text changes.")
    parser.parse_args()
    reports = check_updates()
    report_path = UPDATE_DIR / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps([asdict(report) for report in reports], indent=2),
        encoding="utf-8",
    )
    for report in reports:
        print(f"{report.status.upper():9} {report.policy_file}: {report.message}")
    print(f"Report: {report_path.as_posix()}")


if __name__ == "__main__":
    main()
