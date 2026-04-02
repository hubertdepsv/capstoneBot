## Dependencies [WIP]

## Setup

Make sure to install `pgvector` and `postgresql` through Homebrew to use services.

Start PG from a terminal instance:
```sh
brew services start postgresql
```
You can check with `brew services list`.
Then login to the PG console:
```sh
psql -d postgres
```
On Mac with Homebrow, Postgres creates a default role matching the system username, not `postgres`. You can check that with `\conninfo` once connected.

## Preprocessing

Make sure to have the documents in the `./documents` folder and to have set up the correct path in `process_documents.py`.

You can then run it like so:
```sh
python3 process_documents.py
```

## Database setup

You need to create a `capstone_bot` database. Connection details pull from .env or fall back to default.
```sh
CREATE DATABASE capstone_bot;
```

Then you can run the database setup script:
```sh
python3 setup_db.py
```

### Embeddings

To create and load the embeddings, run:
```sh
python3 load_embeddings.py
```

Stuff I had to change:
- remove the RAG context from the chat history
- logging ended up being pretty useful for prompt engineering
- more time would have resulted in tests
- need to modularize the code

Interesting ideas:
- why not make the RAG a tool? Perhaps it's not always needed? agentic behaviour could be multi tool orchestration or query decomposition
- chat persistence (CRUD)