import os
from langgraph.graph import END
from pydantic import BaseModel
from langgraph.types import interrupt
from langchain.chat_models import init_chat_model
import json
from typing import Optional
from .util import _build_full_date, _parse_number

class PostRequestForm(BaseModel):
    id: str
    firstname: str
    lastname: str


def get_chat_model(config=None):
    # API kjey from env
    api_key = os.getenv("MODEL_API_KEY")

    # model params from config
    model_provider = config.get("llm", {}).get("provider", "openai")
    model = config.get("llm", {}).get("model", "gpt-3.5-turbo")
    temperature = config.get("llm", {}).get("temperature", 0.0)

    if not api_key:
        raise RuntimeError("API_KEY not found in environment variables.")

    llm = init_chat_model(model_provider=model_provider,
                            model=model,
                            temperature=temperature,
                            api_key=api_key)
    
    return llm


def analyze_csv_with_llm(config=None):
    def node_fn(state):
        interrupt({"reason": "status_message", "message": f"A matching dairy farm was found: {state['farm_name']}"})
        interrupt({"reason": "status_message", "message": f"Analyzing CSV data ..."})
        csv_text = state.get("csv_text", "")
        if not csv_text:
            state["llm_analysis"] = "No CSV data provided."
            return state

        # Set up the LLM 
        llm = get_chat_model(config)

        prompt = f"""
<role>
You are an expert data scientist. You are given a CSV file containing data about daily milk production values.
Your task is to find insights from this data and present them in a crisp and concise way.
</role>

<hints>
The csv file will most likely contain german headers, which means you will have to map e.g. the german word 'Tag' to the english word 'day'.
</hints>

<data>
{csv_text}
</data>
"""

        response = llm.invoke(prompt)
        state["llm_analysis"] = response.content
        return state

    return node_fn

def check_csv(config=None):
    def node_fn(state):
        with open("./assets/openapi.yaml", "r") as fp:
            openapi_spec = fp.read()
        prompt=f"""
    <role>
    You are an expert in agriculture and logistics and must evaluate whether a given csv file can be mapped to a given API endpoint.
    To this end, you are given the contents of the csv file as well as the OpenAPI spec of the endpoint.
    If the csv data can be mapped to the endpoint, answer 'yes'. Otherwise, answer with a short explanation as to why you think so.
    </role>

    <hints>
    The csv file will most likely contain german headers, which means you will have to map e.g. the german word 'Tag' to the english word 'day'.
    Only take the daily_milkproduction endpoint into consideration.
    The csv will contain several lines, but the endpoint will only accept single values and not batches. This is ok, the lines will be submitted individually.
    The farm_id and date info will be provided by the user at a later step.
    </hints>

    <csv_data>
    {state["csv_text"]}
    </csv_data>

    <openapi_spec>
    {openapi_spec}
    </openapi_spec>

    Remember: Answer ONLY with yes if the csv is valid. Otherwise provide a short explanation.
    """

        llm = get_chat_model(config)
        response = llm.invoke(prompt)

        if response.content.lower().startswith("yes"):
            return { "is_valid": True }
        else:
            return { "is_valid": False, "llm_analysis": response.content }
    return node_fn

def did_csv_pass(state):
    if state["is_valid"]:
        return "resolve_date"
    else:
        return END
    
def ask_for_farm_name(state):
    farm_name = interrupt({ "reason": "input", "message": "CSV is looking good! Please tell me the name of the farm." })
    return { "farm_name": farm_name }

def farm_lookup(config=None):
    def node_fn(state):

        llm = get_chat_model(config)

        with open("./assets/farm_response.json", "r") as fp:
            farm_data = fp.read()

        prompt = f"""
<role>
You are an expert in company lookups. You are given an index of known companies and a user query and must find the entry that matches best.
</role>

<companies>
{farm_data}
</companies>

<query>
{state["farm_name"]}
</query>

Remember: Answer ONLY with the ID of the farm that matches the query the best. If no farm matches, answer with -1.
"""
        farm_id = int(llm.invoke(prompt).content)

        farm_json = json.loads(farm_data)
        farm_name = "n/a"
        for f in farm_json:
            if f["farm_id"] == farm_id:
                farm_name = f["name"]

        return { "farm_id": farm_id, "farm_name": farm_name }
    
    return node_fn


def detect_date_column(config=None):
    """
    LLM-only step:
      - Look at a CSV preview,
      - Try to identify a date/day column,
      - Decide whether extra context is needed,
      - Compute some possible date columns from the header,
      - Does NOT talk to the user (no interrupts).
    """
    def node_fn(state):
        csv_text = state.get("csv_text", "")
        if not csv_text:
            return {
                "date_column": None,
                "needs_date_context": False,
                "date_context_prompt": None,
                "date_context_hint": None,
                "date_context": None,
                "possible_date_columns": [],
            }

        lines = [l for l in csv_text.splitlines() if l.strip()]
        if not lines:
            return {
                "date_column": None,
                "needs_date_context": False,
                "date_context_prompt": None,
                "date_context_hint": None,
                "date_context": None,
                "possible_date_columns": [],
            }

        header_raw = lines[0]
        header_cols = [h.strip() for h in header_raw.split(";")]
        header_lower = [h.lower() for h in header_cols]

        # Simple heuristic for "likely date columns"
        date_keywords = ["tag", "datum", "date", "day", "datum", "dat"]
        possible_date_columns: List[str] = []
        for orig, lc in zip(header_cols, header_lower):
            if any(k in lc for k in date_keywords):
                possible_date_columns.append(orig)

        max_rows_for_preview = 6
        preview_lines = lines[:max_rows_for_preview]
        csv_preview = "\n".join(preview_lines)

        llm = get_chat_model(config)

        prompt = f"""
<role>
You are an expert data wrangler. You are given a CSV preview (header + a few rows) and
must figure out which column, if any, represents a calendar date or a day-like value
that can be turned into an actual calendar date.

Your job:
1. Identify the single best column that encodes the *date* or *day* for each row.
2. Decide whether we need extra "date context" from the user.
3. Answer strictly as JSON with this schema:

{{
  "date_column": <string or null>,   // exact column name from the header OR null if none
  "needs_context": <true or false>,  // whether we need extra info from the user
  "context_prompt": <string>,        // short, user-facing text explaining what to input
  "context_format_hint": <string>    // machine-facing hint, e.g. "YYYY-MM" or "YYYY"
}}

Notes:
- Column names may be in German, e.g. "Tag" = "day".
- The CSV most likely uses ';' as a separator.
- Be conservative: if you are unsure whether a numeric column is a day or something else, you may set date_column to null.
- The JSON must be valid and must NOT contain comments or extra keys.
</role>

<csv_preview>
{csv_preview}
</csv_preview>
"""

        response = llm.invoke(prompt)
        raw = response.content.strip()

        date_column: Optional[str] = None
        needs_context: bool = False
        context_prompt: Optional[str] = None
        context_format_hint: Optional[str] = None

        try:
            parsed = json.loads(raw)
            date_column = parsed.get("date_column")
            needs_context = bool(parsed.get("needs_context"))
            context_prompt = parsed.get("context_prompt")
            context_format_hint = parsed.get("context_format_hint")
        except Exception:
            # If detection fails, we let the next node ask the user everything
            return {
                "date_column": None,
                "needs_date_context": False,
                "date_context_prompt": None,
                "date_context_hint": None,
                "date_context": None,
                "possible_date_columns": possible_date_columns,
            }

        return {
            "date_column": date_column,
            "needs_date_context": needs_context,
            "date_context_prompt": context_prompt,
            "date_context_hint": context_format_hint,
            "date_context": None,
            "possible_date_columns": possible_date_columns,
        }

    return node_fn


def ask_for_date_context(state):
    """
    Handles user interaction around date information.

    Cases:
      - date_column is None:
          Ask the user which column is the date and optionally for context,
          showing header + possible date columns.
      - date_column is set AND needs_date_context is True:
          Ask for the missing context (e.g. year-month), including hint.
      - Otherwise:
          Do nothing.
    """
    csv_text = state.get("csv_text", "")
    lines = [l for l in csv_text.splitlines() if l.strip()]
    header_raw = lines[0] if lines else "<no header>"

    header_cols = [h.strip() for h in header_raw.split(";")] if lines else []
    date_column = state.get("date_column")
    needs_context = state.get("needs_date_context", False)
    date_context_prompt = state.get("date_context_prompt")
    date_context_hint = state.get("date_context_hint")
    possible_date_columns = state.get("possible_date_columns") or []

    # Build some markdown helpers
    columns_md = "\n".join(f"- `{col}`" for col in header_cols) if header_cols else "- *(no columns found)*"
    possible_md = (
        "\n".join(f"- `{col}`" for col in possible_date_columns)
        if possible_date_columns else ""
    )
    likely_block = (
        f"\n\n**Likely date columns (auto-detected):**\n{possible_md}"
        if possible_md else ""
    )

    # Case 1: LLM couldn't find a usable date column at all
    if not date_column:
        msg = (
            "I could not automatically detect the date column.\n\n"
            "**CSV header row:**\n"
            f"`{header_raw}`\n\n"
            "**Columns:**\n"
            f"{columns_md}"
            f"{likely_block}\n\n"
            "Please tell me which column contains the date. "
            "If it only contains the day number (e.g. `Tag`), also add the month and year.\n\n"
            "**Examples:**\n"
            "- `Datum`  (if the column already has full dates)\n"
            "- `Tag,2025-02`  (if `Tag` is just the day-of-month and the month+year is February 2025)"
        )

        if date_context_hint:
            msg += f"\n\nIf you also include date context, please use the format: `{date_context_hint}`."

        user_answer = interrupt({
            "reason": "input",
            "message": msg,
        })

        parts = [p.strip() for p in str(user_answer).split(",") if p.strip()]
        column_name = parts[0] if parts else None
        date_context = parts[1] if len(parts) > 1 else None

        return {
            "date_column": column_name,
            "date_context": date_context,
            "needs_date_context": False,
            "date_context_prompt": None,
            "date_context_hint": None,
        }

    # Case 2: We have a date column, but need extra context (e.g. just "Tag" = 1,2,3,...)
    if needs_context:
        if not date_context_prompt:
            date_context_prompt = (
                f"I detected that column `{date_column}` encodes only a day-of-month.\n\n"
                "Please provide the missing date context (e.g. year and month)."
            )

        msg = date_context_prompt

        if date_context_hint:
            msg += f"\n\nExpected format: `{date_context_hint}` (for example: `2025-02`)."
        else:
            msg += "\n\nA typical format would be `YYYY-MM`, e.g. `2025-02`."

        user_context = interrupt({
            "reason": "input",
            "message": msg,
        })

        date_context = str(user_context).strip()
        return {
            "date_context": date_context,
            "needs_date_context": False,
        }

    # Case 3: date_column is fine and no context is needed
    return {}



def build_sample_payloads(config=None):
    # read n_rows from config or use a default
    n_rows = config.get("uploader", {}).get("sample_rows", 3) if config else 3

    # simple mapping from German CSV headers to API field names
    header_mapping = {
        "tag": "date",                       # handled specially via _build_full_date
        "menge": "milk_quantity",
        "temp": "milk_temperature",
        "fett": "fat_percentage",
        "eiw": "protein_percentage",
        "zell": "somatic_cell_count",
        "keim": "germ_count",
        "gefr.": "freezing_point",
        "harn": "urea",
        "hemm": "inhibitory_substances",
    }

    def node_fn(state):
        csv_text = state.get("csv_text", "")
        farm_id = state.get("farm_id")
        date_column = state.get("date_column")
        date_context = state.get("date_context")

        if not csv_text:
            return {
                "sample_payloads": [],
                "sample_payloads_json": "[]",
            }

        lines = [l for l in csv_text.splitlines() if l.strip()]
        if len(lines) < 2:
            return {
                "sample_payloads": [],
                "sample_payloads_json": "[]",
            }

        # assume ';' separator as in your sample
        header_raw = lines[0]
        header_cols = [h.strip() for h in header_raw.split(";")]
        header_lower = [h.lower() for h in header_cols]

        # Where is the date column in the CSV?
        date_col_index = None
        if date_column:
            # try exact match first
            if date_column in header_cols:
                date_col_index = header_cols.index(date_column)
            else:
                # try case-insensitive
                lc = date_column.lower()
                if lc in header_lower:
                    date_col_index = header_lower.index(lc)

        sample_payloads = []

        # iterate over data rows
        for row in lines[1: 1 + n_rows]:
            cols = [c.strip() for c in row.split(";")]
            if not any(cols):
                continue

            payload = {}

            # always include farm_id if we have it
            if farm_id is not None:
                payload["farm_id"] = farm_id

            for idx, raw_value in enumerate(cols):
                if idx >= len(header_cols):
                    continue

                col_name = header_cols[idx]
                col_key = header_lower[idx]

                # skip empty value
                if raw_value.strip() == "":
                    continue

                # handle date column
                if date_col_index is not None and idx == date_col_index:
                    full_date = _build_full_date(raw_value, date_context)
                    payload["date"] = full_date
                    continue

                # map to API field name if possible
                field_name = header_mapping.get(col_key)
                if not field_name:
                    # fallback: include under original header name (optional)
                    field_name = col_name

                parsed_value = _parse_number(raw_value)
                payload[field_name] = parsed_value

            # only add if we got something
            if payload:
                sample_payloads.append(payload)

        sample_payloads_json = json.dumps(
            sample_payloads,
            ensure_ascii=False,
            indent=2,
        )

        return {
            "sample_payloads": sample_payloads,
            "sample_payloads_json": sample_payloads_json,
        }

    return node_fn