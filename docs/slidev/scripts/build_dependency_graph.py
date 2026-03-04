# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: skip-file

import os
import pickle
import re
from datetime import datetime

import numpy as np
from dotenv import load_dotenv

from paname.config import _ROOT_PATH


SAVE_PATH = _ROOT_PATH / "docs" / "slidev" / "public" / "mermaids"
SCRIPT_PATH = _ROOT_PATH / "docs" / "slidev" / "scripts"
SAVE_PATH.mkdir(exist_ok=True, parents=True)

# --- CONFIGURATION ---
load_dotenv()

PRIVATE_TOKEN = os.getenv("GITLAB_PEREN_PRIVATE_TOKEN")
GITLAB_URL = "https://code.peren.gouv.fr/"
PROJECT_ID = "135"

# Regex
REGEX_DEPENDENCY = r"Requires\s+#(\d+)"
REGEX_PARENT = r"child\s+of\s+#(\d+)"
PRIORITY_LABEL = "Priority::High"

# Styles
STYLE_MAP = {"status::wip": "blue", "status::ready_to_contribute": "lightblue", "status::review-ready": "green"}


def clean_filename(s):
    """Converts '1. Repo Init' to '1_Repo_Init'"""
    s = s.strip().replace(" ", "_")
    return re.sub(r"(?u)[^-\w.]", "", s)


def fetch_gitlab_data(force_download=False):

    if force_download:

        try:

            """Fetches data and processes relationships once."""
            if not PRIVATE_TOKEN or not PROJECT_ID:
                raise ValueError("Please set .env variables")

            import gitlab

            print("Fetching issues from GitLab...")
            gl = gitlab.Gitlab(GITLAB_URL, private_token=PRIVATE_TOKEN)
            project = gl.projects.get(PROJECT_ID)
            issues = project.issues.list(all=True)

            print("Saving on disk issues from GitLab...")
            filename = f"issues_{datetime.now().strftime('%Y-%m-%d')}.pkl"
            with open(SCRIPT_PATH / filename, "wb") as handle:
                # Save issues
                pickle.dump(issues, handle, protocol=pickle.HIGHEST_PROTOCOL)

        except Exception as e:
            print(f"Tried to download but problem occured with exception {e}.")

    print("loading issues from save on local disk ...")
    pickle_files = list((SCRIPT_PATH).glob("issues_*.pkl"))
    latest_file = max(pickle_files, key=lambda x: datetime.strptime(x.name.split("_")[1].split(".")[0], "%Y-%m-%d"))

    with open(latest_file, "rb") as handle:
        # TODO TEMPORARY FIX
        issues = pickle.load(handle)

    all_issues = {}
    for issue in issues:
        iid_str = str(issue.iid)
        labels_lower = [issue_label.lower() for issue_label in issue.labels]

        double_quote = '"'
        single_quote = "'"

        all_issues[iid_str] = {
            "id": f"ticket_{iid_str}",
            "label": f"#{iid_str} {issue.title.replace(double_quote, single_quote)}",
            "state": issue.state,
            "milestone": issue.milestone["title"] if issue.milestone else "Backlog",
            "priority": (
                "priority" if any(label == PRIORITY_LABEL.lower() for label in labels_lower) else "non_priority"
            ),
            "raw_desc": issue.description or "",
            "labels": labels_lower,
        }
    return all_issues


def fetch_gitlab_csv_from_disk():

    import pandas as pd

    csv_files = list((SCRIPT_PATH).glob("peren-2025-paname-paname_issues_*.csv"))

    if len(csv_files) == 0:
        raise ValueError("No .csv found for issues")

    def extract_date_and_suffix(filename):
        stem = filename.stem
        # Split into date and suffix
        date_part = stem.split("paname_issues_")[1]
        # Extract date
        date_str = date_part.split("(")[0]
        date = datetime.strptime(date_str, "%Y-%m-%d")
        # Extract suffix number if present, default to 0
        suffix = re.search(r"\((\d+)\)$", stem)
        suffix_num = int(suffix.group(1)) if suffix else 0
        return date, suffix_num

    latest_file = max(csv_files, key=lambda x: extract_date_and_suffix(x))

    df = pd.read_csv(latest_file)
    df.columns = df.columns.str.lower()

    def get_priority(labels):
        if np.isnan(df.iloc[6]["labels"]):
            return "non_priority"
        else:
            return "priority" if "priority::high" in labels else "non_priority"

    df["id"] = df["issue id"].astype(str).apply(lambda x: f"ticket_{x}")
    df["priority"] = df["labels"].apply(get_priority)

    df = df.rename(columns={"title": "label", "description": "raw_desc"})
    df["state"] = df["state"].replace({"Open": "opened", "Closed": "closed"})

    # Replace nans with ""
    df["label"] = df["label"].fillna("")
    df["milestone"] = df["milestone"].fillna("")
    df["raw_desc"] = df["raw_desc"].fillna("")

    issues = {
        x: v
        for (x, v) in df[["id", "label", "state", "milestone", "priority", "raw_desc", "labels", "issue id"]]
        .set_index("issue id")
        .iterrows()
    }

    return issues


def process_issues(all_issues):

    # Process Relations
    parent_map = {}
    child_ids = set()
    links = []

    for iid, data in all_issues.items():
        desc = data["raw_desc"]

        # Hierarchy
        parent_match = re.search(REGEX_PARENT, desc, re.IGNORECASE)
        if parent_match:
            parent_iid = parent_match.group(1)
            if parent_iid in all_issues:
                if parent_iid not in parent_map:
                    parent_map[parent_iid] = []
                parent_map[parent_iid].append(iid)
                child_ids.add(iid)

        # Dependencies
        dependencies = re.findall(REGEX_DEPENDENCY, desc, re.IGNORECASE)
        for dep_iid in dependencies:
            if dep_iid in all_issues:
                links.append((f"ticket_{dep_iid}", f"ticket_{iid}"))  # Store as tuple (src, target)

    # Group by Milestone
    milestones_map = {}
    for iid, data in all_issues.items():
        if iid in child_ids:
            continue

        m = data["milestone"]
        p = data["priority"]

        if m not in milestones_map:
            milestones_map[m] = {"priority": [], "non_priority": []}
        milestones_map[m][p].append(iid)

    return {"all_issues": all_issues, "parent_map": parent_map, "milestones_map": milestones_map, "links": links}


def generate_mermaid_string(data_pkg, target_milestones=None):
    """
    Generates Mermaid code.
    If target_milestones is None, generates ALL milestones.
    If target_milestones is a list, generates only those.
    """
    all_issues = data_pkg["all_issues"]
    parent_map = data_pkg["parent_map"]
    milestones_map = data_pkg["milestones_map"]
    links = data_pkg["links"]

    lines = ["flowchart TB"]
    lines.append("    %% Generated by Python Script")

    # If None, use all keys
    if target_milestones is None:
        target_milestones = sorted(milestones_map.keys())
    else:
        # Ensure we only use existing keys
        target_milestones = [m for m in target_milestones if m in milestones_map]

    # --- STYLE HELPER ---
    def get_style(iid):
        d = all_issues[iid]
        nid = d["id"]
        if d["state"] == "closed":
            return f"style {nid} fill:#d3d3d3,stroke:#333"
        for l_key, color in STYLE_MAP.items():
            if l_key in d["labels"]:
                txt = "#fff" if color in ["green", "blue"] else "#000"
                return f"style {nid} fill:{color},stroke:#333,color:{txt}"
        return None

    # --- NODE HELPER ---
    def add_nodes(iid, indent_level=3):
        indent = "    " * indent_level
        d = all_issues[iid]
        nid = d["id"]

        if iid in parent_map:
            lines.append(f'{indent}subgraph {nid}["{d["label"]}"]')
            lines.append(f"{indent}    direction TB")
            for child_iid in parent_map[iid]:
                add_nodes(child_iid, indent_level + 1)
            lines.append(f"{indent}end")
            lines.append(f"{indent}style {nid} fill:#fff,stroke:#333,stroke-dasharray: 5 5")
        else:
            lines.append(f'{indent}{nid}["{d["label"]}"]')
            style = get_style(iid)
            if style:
                lines.append(f"{indent}{style}")

    # --- MAIN LOOP ---
    # We collect all node IDs present in this graph to filter links later
    present_nodes = set()

    for m_title in target_milestones:
        m_data = milestones_map[m_title]
        has_p = len(m_data["priority"]) > 0
        has_np = len(m_data["non_priority"]) > 0

        if not has_p and not has_np:
            continue

        m_id = "M_" + re.sub(r"\W+", "", m_title)
        lines.append(f'    subgraph {m_id}["{m_title}"]')

        # Collect nodes for link filtering
        for iid in m_data["priority"] + m_data["non_priority"]:
            present_nodes.add(all_issues[iid]["id"])
            # Add children IDs too
            if iid in parent_map:
                queue = parent_map[iid][:]
                while queue:
                    child = queue.pop(0)
                    present_nodes.add(all_issues[child]["id"])
                    if child in parent_map:
                        queue.extend(parent_map[child])

        if has_p:
            lines.append(f'        subgraph {m_id}_P["Priority"]')
            for iid in m_data["priority"]:
                add_nodes(iid)
            lines.append("        end")

        if has_np:
            lines.append(f'        subgraph {m_id}_NP["Non-Priority"]')
            for iid in m_data["non_priority"]:
                add_nodes(iid)
            lines.append("        end")

        if has_p and has_np:
            lines.append(f"        {m_id}_P ~~~ {m_id}_NP")

        lines.append("    end")

    # --- LINKS ---
    # 1. Milestone Flow (Only if we are rendering multiple milestones)
    if len(target_milestones) > 1:
        lines.append("\n    %% Milestone Flow")
        for i in range(len(target_milestones) - 1):
            c_id = "M_" + re.sub(r"\W+", "", target_milestones[i])
            n_id = "M_" + re.sub(r"\W+", "", target_milestones[i + 1])
            lines.append(f"    {c_id} --> {n_id}")

    # 2. Issue Dependencies
    lines.append("\n    %% Relations")
    for src, target in links:
        # LOGIC:
        # If showing ALL milestones: show all links.
        # If showing ONE milestone: show link if Source OR Target is in that milestone.
        # (This allows seeing external dependencies)
        if len(target_milestones) > 1:
            lines.append(f"    {src} --> {target}")
        else:
            if src in present_nodes or target in present_nodes:
                lines.append(f"    {src} --> {target}")

    lines.append("\n    %% Styles")
    lines.append("    classDef grey fill:#d3d3d3,stroke:#333,stroke-width:1px;")

    return "\n".join(lines)


def save_to_md(filename, mermaid_code, title, scale=None, font_size=None):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")

        if scale is not None:
            f.write(f'\n <div class="flex justify-center transform scale-{scale} origin-top mt-5"> \n \n')

        f.write("```mermaid\n")

        if font_size is not None:
            f.write(f"%%{{init: {{'themeVariables': {{ 'fontSize': '{font_size}px'}}}}}}%%")

        f.write(mermaid_code)
        f.write("\n```\n")

        if scale is not None:
            f.write("\n </div> \n")

    print(f"Saved: {filename}")


# --- EXECUTION ---
if __name__ == "__main__":
    try:

        # TODO dependencies & inheritence not working yet
        # issues = fetch_gitlab_csv_from_disk()
        issues = fetch_gitlab_data(force_download=True)

        # Process the issues
        issues = process_issues(issues)

        # 1. Generate Overall Graph
        print("Generating Overall Graph...")
        overall_code = generate_mermaid_string(issues, target_milestones=None)
        save_to_md(SAVE_PATH / "Overall_Roadmap.md", overall_code, "Project Roadmap", scale=110, font_size=20)

        # 2. Generate Individual Milestone Graphs

        # TODO control font_size as well
        milestones_scale_dict = {
            "1. Repo initialization": {"scale": None, "font_size": None},
            "2. Interface d'accès modèle standardisée": {"scale": None, "font_size": None},
            "3. MockMIA": {"scale": 140, "font_size": None},
            "4. MIA": {"scale": 120, "font_size": 23},
            "Tests DINUM": {"scale": 120, "font_size": 23},
            "5. Reconstruction extraction techniques": {"scale": None, "font_size": None},
            "6. High level interface : CLI & Report generation": {"scale": None, "font_size": None},
            "7. Deployment": {"scale": None, "font_size": None},
            "8. More on MIAs": {"scale": None, "font_size": None},
        }

        print("Generating Milestone Graphs...")
        for m_title in issues["milestones_map"].keys():
            # Generate code specifically for this milestone
            m_code = generate_mermaid_string(issues, target_milestones=[m_title])

            # Save file
            scale = milestones_scale_dict[m_title].get("scale", 20)
            font_size = milestones_scale_dict[m_title].get("font_size", 20)
            safe_name = clean_filename(m_title)
            save_to_md(
                SAVE_PATH / f"Milestone_{safe_name}.md",
                m_code,
                f"Milestone: {m_title}",
                scale=scale,
                font_size=font_size,
            )

        print("Done.")

    except Exception as e:
        print(f"Error: {e}")
