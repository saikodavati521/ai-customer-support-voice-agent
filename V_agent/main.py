from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, TurnHandlingOptions, inference
from livekit.plugins import langchain as lk_langchain

from config import settings
from lc_agent import ksn_agent

_ = load_dotenv()


class KSNAgent(Agent):
    """KSN product information voice agent backed by a LangChain graph."""

    def __init__(self) -> None:
        super().__init__(
            instructions="You are the KSN product information voice assistant.",
            llm=lk_langchain.LLMAdapter(graph=ksn_agent),
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3", language="multi"),
        tts=inference.TTS(
            model="inworld/inworld-tts-2",
            voice="Olivia",
        ),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            endpointing={
                "mode": "dynamic",
                "alpha": 0.7,
                "min_delay": 0.3,
                "max_delay": 1.8,
            },
        ),
    )

    await session.start(agent=KSNAgent(), room=ctx.room)

    await session.generate_reply(user_input="Greet the user as KSN's product information assistant and ask how you can help.")


if __name__ == "__main__":
    agents.cli.run_app(server)
