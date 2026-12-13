#!/usr/bin/env python3
"""Build independent GDN calibration chats and audit them before tokenization."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 42004
HOLDOUT_NAME = "qwen4_holdout_v1.json"

CODE = (
    "Implement an Elm reducer for a museum audio guide. Skip unavailable tracks while preserving bookmark positions; include examples for empty galleries.",
    "In Kotlin, represent millimetres and micrometres as distinct inline types. Demonstrate exact conversion and overflow detection near the signed limit.",
    "Write an AWK program that folds backslash-continued inventory records. Quoted trailing backslashes must remain literal; clarify how EOF is handled.",
    " design a Haskell parser for ceramic glaze labels with nested parenthetical notes and escaped separators. Show a minimal failing parse before the correction.",
    "Provide a Lua iterator for repeating knitting motifs, interleaving two palettes after every third row without expanding either input motif.",
    "Propose a PostgreSQL constraint and migration to forbid overlapping rehearsal reservations, except when the reservation denotes setup time in another room.",
    "Write a pure Julia function grouping tidal readings into half-open windows defined by a monotonic vector of uneven boundaries. Cover exact boundary hits.",
    "Adapt a Ruby enumerator to merge embroidery instruction streams with different layer numbers. When layer numbers tie, take whichever stream supplied fewer rows so far.",
    "Draft a Swift fixture for an undo stack where changing the scale of a drawing invalidates only geometric operations; colour edits must still be undoable.",
    "Implement a CSS-only print layout for folding a sheet into eight reading panels. Explain which transformations reverse when printing on the back.",
    "In Clojure, compose a transducer that expands abbreviated mineral labels, tags unknown abbreviations, and never needs to hold a full collection.",
    "Produce a SAS data-step snippet for censoring greenhouse sensor readings after a repotting event. Multiple events for one specimen may occur on a single date.",
    "Write a Fortran routine to rotate compass headings represented by paired sine and cosine arrays. Choose a tolerance for renormalizing after repeated rotations.",
    "Make a Zig decoder for a reversible ink colour code whose most significant nibble indicates the number of literal palette entries that follow.",
    "Show an Erlang process protocol for a ticket dispenser with redelivery after timeout. Duplicate submissions must return their original ticket numbers.",
    "Design a Scala algebraic data type for etched sign revisions. Demonstrate a function which refuses to merge revisions targeting different sign materials.",
    "Create a Fish shell function that renames rehearsal WAV files by embedded take number. Supply a dry-run plan and detect case-insensitive collisions.",
    "Implement a Scheme zipper for stepping through nested origami instructions. Deleting the focused fold should move to the next available instruction.",
    "In D, sketch a range adaptor for traversing moss samples in both scan directions without duplicating endpoint entries, including a one-sample transect.",
    "Write a Nix expression building a reference chart from several colour tables. Duplicate colour names should cause an evaluation error with the table names.",
    "Use SQLite recursive CTEs to count downstream outlets in a model canal network. Some channels form cycles; count each outlet once per intake.",
    "In Rust, model a crate of postcards that can be sealed exactly once. Allow previewing postage totals without opening the sealed state.",
    "Give an OCaml implementation of a symmetric difference for zoo feeding schedules stored as sorted lists, using cancellation based on time and enclosure.",
    "Write a TypeScript discriminated union for recording lantern faults. Existing saved records without a severity field must decode to an explicitly unknown state.",
    "Show an R function ranking quilt blocks by contiguous same-colour borders. Compare normalized border length rather than edge count when block widths differ.",
    "In C++, present an input iterator for decoding rows of punched paper tape. Reject dangling sprocket columns and preserve byte offsets for diagnostics.",
    "Give a MATLAB function interpolating violin bridge measurements across missing stations, without extrapolating beyond the first and last reliable readings.",
    "Implement a Forth word that converts the dimensions of a specimen drawer into two nested rectangles; include a stack diagram and a degenerate case.",
    "Use Perl to find repeated stamp designs in a list of filenames despite alias extensions. Retain the filename with the earliest explicitly parsed edition.",
    "Write a tiny Prolog relation that enumerates workshop attendance orders with a mandatory gap after glass cooling. Explain how your formulation terminates.",
    "In Go, stream alternating rows of a weaving grid to two writers. If a writer fails, do not emit any subsequent row and return its row index.",
    "Draft a Common Lisp macro for registering rehearsal cues scoped to an act. Preserve caller argument evaluation order and prevent capture of cue variables.",
)

REASONING = (
    "Three roasters cool at different constant rates. Ash loses 3 degrees/min, Clove loses 5, and Sumac loses 7. Their initial temperatures are 130, 149, and 170. Find the first change in their ordering, and explain simultaneous ties if any.",
    "A rug uses an alternating border of short and long loops. Its perimeter has 74 loops. The two shorter sides each have 12 loops and both start on a long loop clockwise. Can the alternating pattern close if every corner shares exactly one loop with the next side?",
    "A bell rings every 18 minutes from 07:04, a chime every 26 from 07:12. Is there a silent interval exceeding 18 minutes between combined rings at any time? Distinguish shared rings from near misses.",
    "A seed vault shelf contains six drawers: sorrel precedes thyme; juniper touches violet; violet cannot touch thyme; mint is last; rue immediately follows sorrel. Enumerate the legal arrangements.",
    "A canoe travels 4 km upstream in 50 minutes and returns in 30. A paddle drifts freely from the turning point. Estimate its drift time back under the stated constant-speed assumptions.",
    "Two curators independently flag postcards with probabilities 1/5 and 1/3. An unseen vendor removes half of the single-flagged postcards, never double flags. What fraction of the remaining flagged postcards have two flags?",
    "A triangular dye bath has sides 8, 15, and 17. A circular insert touches all three sides. Compute the fraction of bath area not covered; derive the radius without a diagram.",
    "A ferrule failing cold tests is twice as likely to be selected by an inspector. Among selected ferrules one in nine fails. Infer the original failure fraction assuming selection weights are otherwise uniform.",
    "Eight herb jars carry distinct labels. A clerk swaps two labels, then performs a different swap with exactly one endpoint shared. Which observations would identify the original labels uniquely?",
    "In a scale model, flow is proportional to the fourth power of bore radius. Compare two parallel tubes of radius 2 with one whose radius is 2.4; state the percentage relative to the pair.",
    "An archivist paints the six faces of a cubical block, cuts it into 125 equal cubes, then removes all cubes showing exactly two painted faces. How many formerly internal cubes are now exposed in the resulting shape? State your exposure rule.",
    "A silent metronome starts at 11 on a dial. A click adds 7 modulo 20 and a double click adds 11. Find a shortest sequence reaching 2 with no two doubles adjacent.",
    "A catalogue permits one-symbol reading errors only within the middle three characters of each code. Design four five-character codes using only A and B which can correct such errors, or prove that this is impossible if first and last are fixed.",
    "A potter's kiln needs a total of 18 heat units in 7 intervals. Each interval adds 1, 2, or 4 and the last interval must add 4. Count possible sequences if adjacent intervals cannot be identical.",
    "A hill lift has cable length 116 and rises by 20. A revised lift has 4 times the horizontal run and the same slope. Compare the span between corresponding halfway markers measured horizontally and along the cable.",
    "A theatre has tables seating 5 or 7, with exactly ten occupied tables. At least one seat is empty at each 7-seat table. Count how many table mixes could seat 53 guests if each occupied table seats at least four.",
    "The median of five distinct positive batch sizes is ten, and both mean and range are twelve. Is fourteen necessarily included? Supply either a proof or concrete counterexamples.",
    "To exchange 43 brass washers, a dispenser uses packets of 4 and 9. Find the fewest opened packets when it may overshoot by at most 3 but cannot use partial packets.",
    "A bird blind logs two events per minute at most. In any consecutive six minutes it logs exactly seven events. With the first two counts 0 and 1, find all possible values for the third minute under this repeating-window condition.",
    "Five concentric hoops have diameters in arithmetic progression. The inner two diameters sum to 32 and the outer two sum to 68. What area separates the middle hoop from its next outer neighbour?",
    "A sign painter alternates two coats of unequal drying time on three panels. Each panel needs both coats in order, and drying does not occupy the painter. Quantify a schedule when painting takes two minutes, first drying takes six, and final drying takes nine.",
    "A calibrator can weigh a spool to nearest gram with a consistent unknown zero offset. Given readings 88 for two red, 99 for red plus blue, and 110 for two blue spools, which quantities can be inferred and what extra measurement suffices?",
    "A glassblower draws three marbles without replacement from eight green, five amber, and two gray. Conditional on exactly two colours observed, compute the chance gray is represented.",
    "A ring of eight switch latches flips a latch and both neighbours on pressing it. Starting entirely dark, can exactly one latch be lit? Use a modular argument or show the press set.",
    "A compositor can exchange any pair of cards in one move but adjacent swaps are faster: one second each instead of four. For the permutation GABFEC D (ignore spaces), compare best adjacent-only and unrestricted-only sorting costs.",
    "Two timekeepers report rounded minutes: the first clock gains 8 seconds hourly; the second loses 11. Starting synchronized on an exact minute, how soon may their rounded reports differ by a full minute?",
    "A cartographer uses three labels for four trails and no two intersecting trails can share a label. Exactly one trail intersects all others, and the remaining trails form a path. Count label assignments and justify whether all three are required.",
    "A book conservator finds blanks at pages 23, 45, 67, and 89 in a 108-page book. If the pages are printed in folded four-page sheets, list the companion page numbers sharing each affected sheet.",
    "A dairy timer measures seconds using a 7-second and a 13-second sandglass. Starting with both full, time 24 seconds between observable events using the fewest flips; distinguish setup from the timed interval.",
    "One cable drum contains 9 m more wire than another. Moving a quarter of the longer wire to the shorter drum makes the lengths equal. Determine both original lengths and give a quick check.",
    "A pier survey assigns to each plank a mark equal to the sum of neighboring marks modulo 3. On a closed ring of ten planks, what first two marks permit a consistent completion?",
    "A recipe scale rounds each separate addition to 5 g; an alternative weighs only the combined additions. Derive the largest possible discrepancy for six additions when half ties round up.",
)

# Independent tool chats use distinct functions and schemas to exercise the real chat template.
TOOLS = (
    ("canal_gauge", "reach", "Dovetail Narrows", "Read the noon staff-gauge value; omit any downstream inference."),
    ("lookup_glaze_firing", "kiln_tag", "hedgehog-umber", "Find the latest completed bisque cycle for the sample tile."),
    ("trace_cello_bow", "inventory_stamp", "WREN-308", "Locate the bow's last checked shelf before opening the repair drawer."),
    ("survey_heath_plots", "transect", "Oriole Spur", "Fetch the count of tagged heather squares for the spring inspection."),
    ("read_tune_roll", "punch_ref", "RAG-51C", "Retrieve the metrical annotation from the original piano roll."),
    ("pickling_batch_status", "crock_code", "PICK-PUMICE", "Look up whether the brine inspection was signed; leave it read-only."),
    ("identify_diaphragm", "mic_model", "Goldfinch 73", "Get the replacement diaphragm size used for this microphone."),
    ("book_braille_slate", "drawer", "slate-sunstone", "Check which storage slot contains the 24-cell stamping slate."),
    ("find_cairn_sketch", "ridge_section", "Cairn 202B", "Load the ink sketch reference for the westmost stone stack."),
    ("quote_pulley_belt", "pulley_code", "PLOVER-5", "Fetch the recommended belt length, not a purchase request."),
    ("record_marquee_check", "marquee_line", "north lip seven", "Submit a dry inspection entry identifying the loose bulb socket."),
    ("show_pollen_slide", "mount_number", "POL-RAIN-44", "Retrieve the slide description instead of inferring the pollen family."),
    ("inspect_tea_tins", "tin_batch", "flint-oolong", "Check whether the tins arrived with unbroken wax seals."),
    ("look_up_matinee", "programme", "Amber Kettle", "Retrieve the curtain time from the venue schedule, not from memory."),
    ("measure_loom_dent", "reed_slot", "reed-cicada", "Query the reed record for the prepared loom and report the dent count."),
    ("locate_tinplate", "alloy_lot", "SILKFALL-71", "Find the sheet thickness specified for this lantern housing lot."),
    ("query_terrace_drain", "drain_id", "Pewter Run 3", "Check the latest leaf clearance record before drafting the rota."),
    ("scan_hot_foil", "ribbon_batch", "marten-satin", "Find the batch's recommended foil stamping temperature."),
    ("get_seed_archive", "packet_origin", "Nacre Allotment", "Look up the packet germination date using the donation log."),
    ("check_schooner_rig", "standing_line", "saffron forestay", "Pull the inspection note for the named wire without booking work."),
    ("catalogue_flute_case", "felt_tag", "BIRCH-676", "Find the case dimensions before reserving a shelf."),
    ("fetch_gravel_sieve", "tray_ref", "Bramble Tray W", "Read the sieve settings recorded on the sample tray."),
    ("lookup_wreath_ledger", "supplier_tag", "Moss Lantern Co", "Query the latest dried vine delivery date, not the payment balance."),
    ("find_printing_slug", "galleys", "FOXGLOVE-033", "Check the slug width so the galley can be reassembled."),
    ("measure_ferry_slip", "slip_code", "SPINDLE-EAST", "Fetch the last recorded sill depth for the slip."),
    ("locate_fossil_cast", "cast_label", "FROGMOUTH-19", "Find which climate-controlled cabinet holds the plaster replica."),
    ("read_acoustic_baffle", "panel_lot", "baffle-jetty", "Retrieve the mounting spacing from the panel's specification entry."),
    ("status_chalk_order", "packing_slip", "Shale Chalk A7", "Look up remaining cartons; do not generate a replacement order."),
    ("find_bookcloth", "swatch_name", "Garden Cinder", "Get the catalogue reference for the matching linen weave."),
    ("inspect_solar_dial", "plate_serial", "ORCHID-SUNDIAL", "Read the recorded gnomon alignment before making an adjustment."),
    ("locate_tram_tile", "depot_mark", "Keswick Glint 85", "Find the drawer assigned to the ceramic stop-name tile."),
    ("fetch_puppet_joint", "hinge_tag", "CAROB-6H", "Find the wrist hinge type in the puppet construction journal."),
)

# Independent fictional source documents, with distinct subject vocabularies and data per prompt.
DOSSIERS = (
    ("Teal dye-house", "silk,fixative,rinsing trough,shade ticket"), ("Lime observatory", "declination,eye cap,tripod,meridian"),
    ("Sparrow bookbindery", "headband,gathering,paste pot,spine card"), ("Crown cable tram", "grip,turnout,driver flag,haul rope"),
    ("Amber ceramic gallery", "porcelain,earthenware,bisque,kiln shelf"), ("Quartz wetland tower", "reed bed,egret nest,water line,footbridge"),
    ("Alder costume shop", "basting thread,sleeve,fringe,swatch"), ("Gorse seed exchange", "chard,lovage,salsify,amaranth"),
    ("Juniper cabinet works", "dovetail,bevel,veneer,saw kerf"), ("Opal cider press", "hopper,cask,apple skin,slate floor"),
    ("Elm river lock", "sluice pin,stern cable,pier light,bank gauge"), ("Pumice print room", "gripper,plate bed,roller,octavo"),
    ("Mint sash workshop", "casement,cam catch,glazing tape,sash weight"), ("Thistle fossil table", "ammonite,shale bed,mudstone,cast"),
    ("Carob terrain studio", "contour stencil,tint,hachure,fold line"), ("Finch acoustic archive", "reel flange,sine sweep,cue mark,attenuator"),
    ("Willow basket market", "split cane,strap,reed coil,ash splint"), ("Flint planetarium", "shutter,fisheye,star ball,dome rail"),
    ("Plover toy mill", "spool wheel,paint mask,axle pin,marionette"), ("Iris paper orchard", "rose leaf,blotter,stamen,trace card"),
    ("Fennel puppet hall", "heel cord,head bar,hinge cloth,stage drape"), ("Hazel pier theatre", "cyclorama,footlight,trap door,prompt book"),
    ("Pigeon postal annex", "ink pad,penny stamp,route pouch,address tile"), ("Lapis lamp conservatory", "mantle,copper shim,optical hood,paraffin"),
    ("Tern violin bench", "sound post,purfling,bridge foot,bow screw"), ("Ochre mosaic court", "grout sand,tessera,pattern board,mortar"),
    ("Larch weather cabin", "wind vane,rain cup,barometer,sleet ruler"), ("Nacre tea cellar", "oolong,green twig,clay cup,storage tin"),
    ("Shale ferrule shed", "brass ring,mandrel,waxed thread,reamer"), ("Beryl sundial garden", "pedestal,shadow card,latitude band,flat pin"),
    ("Sage lens foundry", "polish disc,annealing rack,spline,filter ring"), ("Pearl stage boathouse", "cleat,deck splice,fender,hatch cover"),
)


def long_prompt(i, site, glossary):
    rng = random.Random(SEED + i)
    terms = glossary.split(",")
    rows = {f"{site[0]}{i:02}-{j:02}": (rng.choice(terms), rng.randrange(1, 96), rng.randrange(101, 995),
                                         rng.choice(("provisional", "confirmed", "superseded")))
            for j in range(1, 41 + i % 9)}
    first, last = list(rows)[3], list(rows)[-4]
    formats = (
        lambda k, t, n, b, s: f"{k} | material={t} | drawer {n} | tenths {b} | {s}",
        lambda k, t, n, b, s: f"{k}: {b} ticks on the {t} reading (locker {n}; {s}).",
        lambda k, t, n, b, s: f"- {k} / {s}: shelf {n} registers {b} ticks for {t}.",
        lambda k, t, n, b, s: f"<tag id='{k}' item='{t}' bay='{n}' score='{b}' flag='{s}'/>",
    )
    instruction = (
        f"Compare the recorded readings on {first} and {last}; state their difference in ticks.",
        f"For the material on {last}, find the highest confirmed reading and give the tag and bay.",
        f"Find intervening confirmed entries with the material of {first}; return the IDs chronologically.",
        f"Determine whether the tag on {last} supersedes a reading of the same material; cite applicable tags.",
    )[i % 4]
    context = "\n".join(formats[i % 4](k, *v) for k, v in rows.items())
    return f"Inventory evidence from {site}\n{context}\n\n{instruction} Treat printed tag order as time order."


def build_prompts():
    tools = [(f"For {value}, {request[0].lower()}{request[1:]} Use the available registry function.",
              [{"type": "function", "function": {"name": fn, "description": f"Registry lookup for {key.replace('_', ' ')} records.",
               "parameters": {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]}}}])
             for fn, key, value, request in TOOLS]
    categories = {"code": [(s, None) for s in CODE], "reasoning": [(s, None) for s in REASONING],
                  "tool-calling": tools,
                  "long-context": [(long_prompt(i, *spec), None) for i, spec in enumerate(DOSSIERS)]}
    prompts = []
    for category, entries in categories.items():
        if len(entries) != 32:
            raise ValueError(f"expected 32 {category} prompts")
        val = set(random.Random(f"{SEED}:{category}").sample(range(32), 8))
        for i, (text, schema) in enumerate(entries):
            prompt = {"id": f"gdn-{category}-{i:02}", "category": category, "split": "val" if i in val else "train",
                      "messages": [{"role": "user", "content": text.strip()}]}
            if schema:
                prompt["tools"] = schema
            prompts.append(prompt)
    return sorted(prompts, key=lambda p: p["split"])


def find_holdout(explicit=None):
    explicit = explicit or os.environ.get("QWEN4_HOLDOUT_PATH")
    paths = [Path(explicit).expanduser()] if explicit else [
        ROOT / "evals" / HOLDOUT_NAME, ROOT / "holdout_v1" / HOLDOUT_NAME,
        Path.home() / "Documents/Local AI Acceleration/cold-selector-sprint" / HOLDOUT_NAME,
    ]
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{HOLDOUT_NAME} not found; supply --holdout or QWEN4_HOLDOUT_PATH")


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)


def _words(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _shingles(words, n=6):
    return (words[i:i + n] for i in range(len(words) - n + 1))


def audit_prompts(prompts, holdout=None):
    phase2 = sorted((ROOT / "evals").glob("phase2_*.json"))
    if not phase2:
        raise FileNotFoundError("no evals/phase2_*.json files to audit")
    paths = {*phase2, find_holdout(holdout)}
    # Audit both frozen copies if an explicit path and the in-repo copy coexist.
    in_repo = ROOT / "evals" / HOLDOUT_NAME
    if in_repo.is_file():
        paths.add(in_repo)
    protected, source_hashes = {}, {}
    for path in sorted(paths):
        payload = path.read_bytes()
        source_hashes[path.name] = hashlib.sha256(payload).hexdigest()
        for s in _strings(json.loads(payload)):
            for shingle in _shingles(_words(s)):
                protected.setdefault(shingle, path.name)
    seen = set()
    for prompt in prompts:
        text = _words(prompt["messages"][0]["content"])
        if len(text) < 6 or text in seen:
            raise ValueError(f"short or duplicate prompt: {prompt['id']}")
        seen.add(text)
        for s in _strings([prompt["messages"], prompt.get("tools", [])]):
            clash = next((w for w in _shingles(_words(s)) if w in protected), None)
            if clash:
                raise ValueError(f"{prompt['id']} overlaps {protected[clash]}: {' '.join(clash)}")
    return source_hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="naked oQ3e checkpoint with tokenizer files")
    ap.add_argument("--holdout", type=Path, help=f"path to the sealed {HOLDOUT_NAME}")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    prompts = build_prompts()
    audited = audit_prompts(prompts, args.holdout)
    tool = ROOT / "tools/qwen4_chat_helper.py"
    payload = "".join(json.dumps({"messages": p["messages"], "tools": p.get("tools"), "reasoning_effort": "low"}) + "\n"
                      for p in prompts)
    proc = subprocess.run([sys.executable, str(tool), "--model", str(args.model)], input=payload, text=True,
                          stdout=subprocess.PIPE, check=True, timeout=120)
    hello, *responses = map(json.loads, proc.stdout.splitlines())
    if not hello.get("ready") or len(responses) != len(prompts):
        raise RuntimeError(f"tokenizer returned incomplete output: {hello}")
    for p, r in zip(prompts, responses):
        if not r.get("ok"):
            raise RuntimeError(f"{p['id']}: {r}")
        if not 32 <= len(r["ids"]) <= 4064:
            raise ValueError(f"{p['id']}: token count out of capture bounds")
        p["prompt_ids"] = r["ids"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            for p in prompts:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
            f.close()
            os.replace(tmp, args.out)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"wrote {len(prompts)} prompts (96 train / 32 val); no shared 6-word shingles with {', '.join(audited)}")


if __name__ == "__main__":
    main()
