const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const providerPill = document.getElementById("provider-pill");
const chunkCountEl = document.getElementById("chunk-count");
const sourceListEl = document.getElementById("source-list");
const clearBtn = document.getElementById("clear-chat-btn");

const history = [];

function appendMessage(role, text, citations = []) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  if (citations.length > 0) {
    const citWrap = document.createElement("div");
    citWrap.className = "citations";
    citations.forEach((c) => {
      const tag = document.createElement("span");
      tag.className = "citation-tag";
      tag.textContent = `${c.source_file} · ${c.section} (${c.score})`;
      citWrap.appendChild(tag);
    });
    bubble.appendChild(citWrap);
  }

  wrapper.appendChild(bubble);
  messagesEl.appendChild(wrapper);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrapper;
}

async function loadStatus() {
  try {
    const [healthRes, sourcesRes] = await Promise.all([
      fetch("/health"),
      fetch("/api/sources"),
    ]);
    const health = await healthRes.json();
    const sources = await sourcesRes.json();

    providerPill.textContent = health.provider;
    chunkCountEl.textContent = health.indexed_chunks;

    sourceListEl.innerHTML = "";
    sources.files.forEach((f) => {
      const li = document.createElement("li");
      li.textContent = f;
      sourceListEl.appendChild(li);
    });
  } catch (err) {
    providerPill.textContent = "offline";
  }
}

async function askQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed) return;

  appendMessage("user", trimmed);
  inputEl.value = "";
  sendBtn.disabled = true;

  const thinkingEl = appendMessage("assistant", "Searching campus knowledge base...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: trimmed, history }),
    });
    const data = await res.json();
    thinkingEl.remove();

    if (!res.ok) {
      appendMessage("assistant", data.detail || "Error generating response.");
      return;
    }

    appendMessage("assistant", data.answer, data.citations || []);
    history.push({ role: "user", content: trimmed });
    history.push({ role: "assistant", content: data.answer });
  } catch (err) {
    thinkingEl.remove();
    appendMessage("assistant", "Network error talking to backend server.");
  } finally {
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

formEl.addEventListener("submit", (e) => {
  e.preventDefault();
  askQuestion(inputEl.value);
});

document.querySelectorAll(".prompt-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    askQuestion(btn.dataset.prompt || btn.textContent);
  });
});

clearBtn.addEventListener("click", () => {
  history.length = 0;
  messagesEl.innerHTML = "";
  appendMessage(
    "assistant",
    "Conversation cleared. Ask anything about Amity University Bengaluru!"
  );
});

loadStatus();
