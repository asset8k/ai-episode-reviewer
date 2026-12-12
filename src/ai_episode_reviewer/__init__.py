"""AI Episode Reviewer."""


def main() -> None:
    import uvicorn

    uvicorn.run("ai_episode_reviewer.app:app", host="127.0.0.1", port=8000)
