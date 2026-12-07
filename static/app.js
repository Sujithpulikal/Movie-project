const searchForm = document.querySelector("#search-form");
const searchStatus = document.querySelector("#search-status");
const results = document.querySelector("#results");
const chatForm = document.querySelector("#chat-form");
const chatStatus = document.querySelector("#chat-status");
const messages = document.querySelector("#messages");
const metrics = document.querySelector("#metrics");
let history = [];
let activeChat;

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

async function post(path, data, signal) {
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data),
    signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const detail = typeof error.detail === "string" ? error.detail : "Check your input and try again.";
    throw new Error(detail);
  }
  return response;
}

function showRanking(label, items, semantic = false, detail = "") {
  const column = element("div", "");
  column.className = "ranking";
  column.append(element("h3", label));
  if (detail) column.append(element("p", detail));
  if (items?.length) {
    const list = element("ol", "");
    for (const {movie, score} of items) {
      const card = element("li", "");
      const scoreLabel = element("p", semantic ? score.toFixed(4) : String(score));
      scoreLabel.className = "score";
      card.append(
        element("h4", movie.title),
        element("p", movie.genres.join(" · ")),
        element("p", movie.description),
        scoreLabel,
      );
      list.append(card);
    }
    column.append(list);
  } else if (!detail) {
    column.append(element("p", "No films match this query."));
  }
  results.append(column);
}

searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter || searchForm.querySelector("button");
  if (button.disabled) return;
  const query = searchForm.elements.query.value.trim();
  const mode = searchForm.elements.mode.value;
  results.replaceChildren();
  if (!query) {
    searchStatus.textContent = "Enter a title, genre, or plot.";
    return;
  }
  button.disabled = true;
  results.classList.toggle("compare", mode === "compare");
  searchStatus.textContent = "Searching…";
  try {
    const data = await (await post("/api/search", {query, mode})).json();
    if (data.keyword) showRanking("Keyword · matching words", data.keyword);
    if (data.semantic) {
      showRanking("Semantic · cosine similarity", data.semantic.results, true,
        `Embedding dimension: ${data.semantic.dimension}`);
    }
    if (data.semantic_error) showRanking("Semantic · cosine similarity", null, true, data.semantic_error);
    searchStatus.textContent = "";
  } catch (error) {
    searchStatus.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

function scrollChat() {
  messages.scrollTop = messages.scrollHeight;
}

function addMessage(role, text) {
  const wrapper = element("div", "");
  wrapper.className = "message";
  const body = element("p", text);
  wrapper.append(element("strong", role), body);
  messages.append(wrapper);
  scrollChat();
  return body;
}

function renderReply(body, reply) {
  const text = reply.replace(/^([ \t]*)\*[ \t]+(?=\S)/gm, "$1• ");
  const content = document.createDocumentFragment();
  let offset = 0;
  const emphasis = /\*\*([^*\n]+)\*\*|(?<!\*)\*(?![\s*])([^*\n]+)\*(?!\*)/g;
  for (const match of text.matchAll(emphasis)) {
    const formatted = match[1] === undefined ? element("em", match[2]) : element("strong", match[1]);
    content.append(text.slice(offset, match.index), formatted);
    offset = match.index + match[0].length;
  }
  content.append(text.slice(offset));
  body.replaceChildren(content);
}

async function readChat(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      pending += decoder.decode(value, {stream: !done});
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (line.trim()) onEvent(JSON.parse(line));
      }
      if (done) {
        if (pending.trim()) throw new Error("The stream ended mid-event.");
        break;
      }
    }
  } finally {
    await reader.cancel();
    reader.releaseLock();
  }
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (activeChat) return;
  const message = chatForm.elements.message.value.trim();
  if (!message) {
    chatStatus.textContent = "Enter a message.";
    return;
  }
  const request = {message, history};
  for (const setting of ["temperature", "top_p"]) {
    const value = chatForm.elements[setting].value;
    if (value !== "") request[setting] = Number(value);
  }
  const controller = new AbortController();
  activeChat = controller;
  const button = chatForm.querySelector("button");
  button.disabled = true;
  chatForm.elements.message.value = "";
  metrics.textContent = "";
  chatStatus.textContent = "Waiting for Gemini…";
  addMessage("You", message);
  const start = performance.now();
  let firstText;
  let reply = "";
  let replyBody;
  let terminal;

  try {
    const response = await post("/api/chat", request, controller.signal);
    await readChat(response, (event) => {
      if (controller.signal.aborted) return;
      if (event.type === "retry") {
        reply = "";
        replyBody?.parentElement.remove();
        replyBody = undefined;
        firstText = undefined;
        chatStatus.textContent = "Retrying Gemini…";
      }
      if (event.type === "text") {
        reply += event.text;
        if (!replyBody && reply.trim()) replyBody = addMessage("Gemini", "");
        if (replyBody) {
          renderReply(replyBody, reply);
          firstText ??= performance.now() - start;
          chatStatus.textContent = "Gemini is replying…";
          scrollChat();
        }
      }
      if (event.type === "done") terminal = event;
    });
    if (controller.signal.aborted) return;
    if (!terminal?.complete || !reply.trim()) {
      throw new Error(terminal?.error || "The reply ended without a completion event.");
    }
    history = [...history, {user: message, model: reply}].slice(-4);
    chatStatus.textContent = "";
  } catch (error) {
    if (!controller.signal.aborted) {
      chatStatus.textContent = reply.trim() ? `Incomplete reply. ${error.message}` : error.message;
    }
  } finally {
    if (activeChat === controller) {
      const duration = performance.now() - start;
      const first = firstText === undefined ? "unavailable" : `${Math.round(firstText)} ms`;
      metrics.textContent = `First text: ${first} · Total: ${Math.round(duration)} ms · ` +
        `Input tokens: ${terminal?.input_tokens ?? "unavailable"} · ` +
        `Output tokens: ${terminal?.output_tokens ?? "unavailable"}`;
      activeChat = undefined;
      button.disabled = false;
    }
  }
});

document.querySelector("#clear-chat").addEventListener("click", () => {
  activeChat?.abort();
  activeChat = undefined;
  history = [];
  messages.replaceChildren();
  metrics.textContent = "";
  chatStatus.textContent = "";
  chatForm.querySelector("button").disabled = false;
  chatForm.elements.message.value = "";
  chatForm.elements.message.focus();
});
