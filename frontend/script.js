const API = "http://127.0.0.1:8000";

async function post(path, body) {
    const response = await fetch(API + path, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body)
    });

    const data = await response.json();

    if (!response.ok) {
        throw new Error(data.detail || "API request failed");
    }

    return data;
}

async function sendChat() {
    const result = document.getElementById("chatResult");
    result.textContent = "Thinking...";

    try {
        const response = await post("/chat", {
            query: document.getElementById("question").value
        });

        result.textContent = response.answer;
    } catch (error) {
        result.textContent = error.message;
    }
}

async function runAgent() {
    const result = document.getElementById("agentResult");
    const controls = document.getElementById("approvalControls");

    result.textContent = "Running agent...";
    controls.innerHTML = "";

    try {
        const response = await post("/agent/run", {
            query: document.getElementById("agentQuestion").value
        });

        result.textContent = JSON.stringify(response, null, 2);

        if (response.pending_action) {
            const actionId = response.pending_action.action_id;

            controls.innerHTML = `
                <p>Agent requests human approval for:
                   ${response.pending_action.tool}</p>
                <button class="approve" onclick="approveAction('${actionId}', true)">
                    Approve
                </button>
                <button class="reject" onclick="approveAction('${actionId}', false)">
                    Reject
                </button>
            `;
        }
    } catch (error) {
        result.textContent = error.message;
    }
}

async function approveAction(actionId, approved) {
    try {
        const response = await post(
            `/agent/approve/${actionId}`,
            {approved}
        );

        document.getElementById("agentResult").textContent =
            JSON.stringify(response, null, 2);

        document.getElementById("approvalControls").textContent =
            "Approval decision recorded.";
    } catch (error) {
        alert(error.message);
    }
}

async function searchDocs() {
    const result = document.getElementById("searchResult");

    try {
        const response = await post("/search", {
            query: document.getElementById("searchQuestion").value
        });

        result.textContent = JSON.stringify(response, null, 2);
    } catch (error) {
        result.textContent = error.message;
    }
}

async function checkHealth() {
    const result = document.getElementById("healthResult");

    try {
        const response = await fetch(API + "/health");
        result.textContent = JSON.stringify(await response.json(), null, 2);
    } catch (error) {
        result.textContent = error.message;
    }
}