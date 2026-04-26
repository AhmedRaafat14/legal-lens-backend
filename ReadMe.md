# Legal Lens

This is the Legal Lens project for interacting with our blocks API as a starting points, and provide natuaral language communication with our backend blocks via APIs.

**Please,** check the full [project plan](./docs/project_plan.md) for more details about the expectations of this project and get an idea on the current state of it at any point of time.

## 📋 Prerequisites

* Python 3.12+
* Rust
* Pip
* AWS CLI

## 📚 Documentation

You can read more about different parts of the project and more technical depth in the [docs](./docs/):

* [Project Design](./docs/project_design.md)
* [Extending the System](./docs/extending_the_system.md)
  * [Add new Tool](./docs/extending_the_system.md#adding-a-new-tool)
  * [Add new Agent](./docs/extending_the_system.md#creating-a-new-agent)
  * [Add new FastAPI Endpoint](./docs/extending_the_system.md#adding-a-new-api-endpoint)
  * [Add new PydanticModel](./docs/extending_the_system.md#creating-new-pydantic-models)
* [UI](./docs/streamlit_ui.md)
* [Create Agent Profiles](./docs/creating_agent_profiles.md)
* [Create Graph Configurations](./docs/creating_graph_configurations.md)
* [Add Deterministic Workflows](./docs/add_determinstic_workflows.md)
* [MCP Agent Node](./docs/mcp_agent_node.md)

## 📚 Installation

To install this project, you will have to make sure you have Rust installed it is needed for the `pydantic` dependency to run.

You can do it easily like this:

```shell
$ curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
$ source $HOME/.cargo/env
```

Once done, you can move to install the project requirements. We have crafted a [Makefile](./Makefile) to help you with installing and running the project.

As always, it is better to create a `venv` when working with Python. A virtual environment which you can add and enable it by running the following:

```shell
$ make setup
```

Then you can install the requirements by running:

```shell
$ make install
```

## 🛠️ Development

As you are building the application, and might be adding new endpoints as you go you will need to test this.

There is an easy way to test this directly, even before adding the endpoint/feature to the UI by just running the `main` app:

```shell
$ make run
```

This will bring the app (FastAPI application) up & running for you. You then test whatever endpoint you want by running some curl requests.

Or, better use something like the HTTP client as defined [here](./requests/chat-api.http) to test the API.

**But, what if I want to test the UI?**

This is very easy as just running:

```shell
$ make ui
```

This will start the Streamlit server and open the UI in your default web browser. Make sure the FastAPI backend is running (`make run`) before starting the UI.

**Tip,** you can run this command only and it will just run the backend as well as the UI at once.

```shell
$ make up
```

## Run Tests

You can run the unit tests in this project in two ways;

**First,** running a specific file using this command:

```shell
$ make test-file test_agent_node.py
```

**Second,** running all tests using this command:

```shell
$ make test
```

Make sure to run this anytime you make changes in `llm/, core/, py_models/, services/` directories.

## Git Hooks

We are using `pre-commit` [framework](https://pre-commit.com/) to add a git commit hook that will run with every commit you do.
This hook will verify that our dependencies in the `requirements.txt` is up-to-date with the lates version on PyPi.

You need to add it rto your local untracked `.git/` folder by running:

```shell
$ make install-hooks
```

After that, every commit you add it will execute the `.github/scripts/check_deps.py`.

Example:

```shell
$ git commit -m "message"
[WARNING] Unstaged files detected.
[INFO] Stashing unstaged files to /Users/raafat/.cache/pre-commit/patch1745962398-11195.
Check for outdated PyPI dependencies.....................................Passed
- hook id: check-pypi-deps
- duration: 7.47s

🔍 Checking dependencies...

🚨 The following packages have newer versions available:
 - pydantic: 2.11.3 → 2.11.4
 - langgraph: 0.3.34 → 0.4.0

⚠️ Warning: Some dependencies are outdated. (Commit NOT blocked)
```

**What if you want to run the hook before adding or commiting any files?**

You can do this in **two** ways:

* First, by running all hooks we have:

```shell
$ venv/bin/pre-commit run --all-files
```

* Second, run a specific pre-commit hook we have, usefual when we add more in the future:

```shell
$ pre-commit run check-pypi-deps --all-files

Check for outdated PyPI dependencies.....................................Passed
- hook id: check-pypi-deps
- duration: 7.57s

🔍 Checking dependencies...

🚨 The following packages have newer versions available:
 - pydantic: 2.11.3 → 2.11.4
 - langgraph: 0.3.34 → 0.4.0

⚠️ Warning: Some dependencies are outdated. (Commit NOT blocked)
```

You can run with the `-v` flag for debug mode.

## How it Works?

The following diagram shows how the application process a request:

![Agents Graph Flow](./docs/images/agents_graph_flow.png)
