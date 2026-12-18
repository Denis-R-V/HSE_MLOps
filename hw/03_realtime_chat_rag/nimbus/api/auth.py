import os

from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

load_dotenv()

security = HTTPBearer(auto_error=False)

TOKENS = {
    os.environ[f"TOKEN_{user.upper()}"]: user
    for user in ("alice", "anton", "olga", "boris")
}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> str:
    if credentials is None or credentials.credentials not in TOKENS:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return TOKENS[credentials.credentials]