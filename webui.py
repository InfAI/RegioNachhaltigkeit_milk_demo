import chainlit as cl
import yaml
from langgraph_app.workflow import build_workflow
from dotenv import load_dotenv
import uuid
from langgraph.types import Command
import pandas as pd

AGENT_KEY = "agent"
THREAD_ID_KEY = "thread_id"
CSV_TEXT_KEY = "csv_text"
CSV_NAME_KEY = "csv_name"


async def run_graph(agent, thread_id: str, initial_state: dict):
    """Run the LangGraph app, handling interrupts until completion."""
    conf = {"configurable": {"thread_id": thread_id}}

    # First invocation
    if hasattr(agent, "ainvoke"):
        state = await agent.ainvoke(initial_state, config=conf)  # type: ignore[arg-type]
    else:
        state = agent.invoke(initial_state, config=conf)  # type: ignore[call-arg]

    # Handle interrupts in a loop
    while "__interrupt__" in state:
        intr = state["__interrupt__"][0].value
        reason = intr.get("reason")

        if reason == "input":
            res = await cl.AskUserMessage(
                content=intr["message"],
                timeout=30,
            ).send()
            cmd = Command(resume=res["output"])
        elif reason == "status_message":
            await cl.Message(content=intr["message"]).send()
            cmd = Command(resume=True)
        else:
            await cl.Message(
                content=f"Unknown interrupt reason: {reason}"
            ).send()
            return state

        if hasattr(agent, "ainvoke"):
            state = await agent.ainvoke(cmd, config=conf)  # type: ignore[arg-type]
        else:
            state = agent.invoke(cmd, config=conf)  # type: ignore[call-arg]

    return state

@cl.on_chat_start
async def chat_start():
    load_dotenv()
    with open("config/settings.yaml") as f:
        config = yaml.safe_load(f)

    await cl.Message(content="Initializing agent ...").send()

    agent = build_workflow(config)
    thread_id = str(uuid.uuid4())

    cl.user_session.set(AGENT_KEY, agent)
    cl.user_session.set(THREAD_ID_KEY, thread_id)

    # Ask for exactly one CSV file
    files = await cl.AskFileMessage(
        content="Please upload a CSV file to begin!",
        accept={"text/csv": [".csv"]},
        max_files=1,
    ).send()

    text_file = files[0]

    with open(text_file.path, "r", encoding="utf-8") as f:
        csv_text = f.read()

    df = pd.read_csv(text_file.path, delimiter=";")

    elements = [cl.Dataframe(data=df, display="inline", name="Dataframe")]

    await cl.Message(content="The CSV file has been loaded", elements=elements).send()

    cl.user_session.set(CSV_TEXT_KEY, csv_text)
    cl.user_session.set(CSV_NAME_KEY, text_file.name)

    await cl.Message(
        content=(
            f"`{text_file.name}` uploaded!"
        ), elements=elements
    ).send()

    await cl.Message(
        content=(
            f"Starting analysis now..."
        )
    ).send()

    # trigger workflow
    initial_state = {
        "csv_text": csv_text,
        "llm_analysis": "",
        "is_valid": False,
        "farm_name": "",
        "farm_id": "",
        "date_column": None,
        "date_context": None,
        "sample_payloads": [],
        "sample_payloads_json": "",
    }

    final_state = await run_graph(agent, thread_id, initial_state)

    # Send outputs
    sample_payloads_json = final_state.get("sample_payloads_json")
    llm_analysis = final_state.get("llm_analysis")

    if llm_analysis:
        await cl.Message(content=llm_analysis).send()

    sample_payloads_json_md = f"```json\n{sample_payloads_json}\n```"

    if sample_payloads_json:
        await cl.Message(content=sample_payloads_json_md).send()
    

@cl.on_message
async def on_message(msg: cl.Message):
    await cl.Message(
        content="The CSV has already been processed. Restart the chat to upload a new file."
    ).send()