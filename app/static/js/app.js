// BiztelAI Shop Floor Copilot - Multi-Turn Chat UI

document.addEventListener("DOMContentLoaded", () => {
    const queryForm = document.getElementById("queryForm");
    const questionInput = document.getElementById("questionInput");
    const submitBtn = document.getElementById("submitBtn");
    const voiceBtn = document.getElementById("voiceBtn");
    const voiceStatus = document.getElementById("voiceStatus");
    const newChatBtn = document.getElementById("newChatBtn");

    const chatContainer = document.getElementById("chatContainer");
    const emptyState = document.getElementById("emptyState");
    const chatFeed = document.getElementById("chatFeed");

    let sessionThreadId = createThreadId();
    let isSubmitting = false;

    function createThreadId() {
        return "thread-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 7);
    }

    // Auto-resize textarea
    function autoResize() {
        questionInput.style.height = "auto";
        questionInput.style.height = Math.min(questionInput.scrollHeight, 140) + "px";
    }

    questionInput.addEventListener("input", autoResize);

    // Enter submits, Shift+Enter adds newline
    questionInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });

    queryForm.addEventListener("submit", (e) => {
        e.preventDefault();
        handleSend();
    });

    // Clickable starter questions on empty welcome screen
    document.querySelectorAll(".starter-card").forEach((card) => {
        card.addEventListener("click", () => {
            if (isSubmitting) return;
            const q = card.getAttribute("data-q");
            if (q) {
                questionInput.value = q;
                autoResize();
                handleSend();
            }
        });
    });

    // New Chat / Clear Thread
    newChatBtn.addEventListener("click", () => {
        if (isSubmitting) return;
        sessionThreadId = createThreadId();
        chatFeed.innerHTML = "";
        chatFeed.classList.add("hidden");
        emptyState.classList.remove("hidden");
        questionInput.value = "";
        autoResize();
        questionInput.focus();
    });

    function scrollToBottom() {
        chatContainer.scrollTo({
            top: chatContainer.scrollHeight,
            behavior: "smooth"
        });
    }

    async function handleSend() {
        const question = questionInput.value.trim();
        if (!question || isSubmitting) return;

        isSubmitting = true;
        submitBtn.disabled = true;

        emptyState.classList.add("hidden");
        chatFeed.classList.remove("hidden");

        appendUserMessage(question);
        questionInput.value = "";
        autoResize();

        const loadingRow = appendLoadingBubble();
        scrollToBottom();

        try {
            const res = await fetch("/api/query", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    question,
                    provider: "auto",
                    thread_id: sessionThreadId
                })
            });

            const data = await res.json();
            loadingRow.remove();

            if (!res.ok) {
                appendErrorBubble(data.error || "Request failed. Please try again.");
            } else {
                appendAssistantMessage(data);
            }
        } catch (err) {
            console.error(err);
            loadingRow.remove();
            appendErrorBubble("Network error. Could not reach the copilot server.");
        } finally {
            isSubmitting = false;
            submitBtn.disabled = false;
            scrollToBottom();
            questionInput.focus();
        }
    }

    function appendUserMessage(text) {
        const row = document.createElement("div");
        row.className = "msg-row user";

        const bubble = document.createElement("div");
        bubble.className = "user-bubble";
        bubble.textContent = text;

        row.appendChild(bubble);
        chatFeed.appendChild(row);
    }

    function appendLoadingBubble() {
        const row = document.createElement("div");
        row.className = "msg-row assistant";

        const card = document.createElement("div");
        card.className = "assistant-card";

        const body = document.createElement("div");
        body.className = "assistant-body";
        body.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;

        card.appendChild(body);
        row.appendChild(card);
        chatFeed.appendChild(row);
        return row;
    }

    function appendAssistantMessage(data) {
        const row = document.createElement("div");
        row.className = "msg-row assistant";

        const card = document.createElement("div");
        card.className = "assistant-card";

        // Show warning banner only when a superseded SOP revision is referenced
        if (data.revision_alert && data.revision_alert.type === "warning") {
            const alertDiv = document.createElement("div");
            alertDiv.className = "assistant-alert";
            alertDiv.innerHTML = formatMarkdown(data.revision_alert.message);
            card.appendChild(alertDiv);
        }

        const body = document.createElement("div");
        body.className = "assistant-body";
        body.innerHTML = formatMarkdown(data.answer);
        card.appendChild(body);

        if (data.citations && data.citations.length > 0) {
            const citBar = document.createElement("div");
            citBar.className = "assistant-citations";

            const heading = document.createElement("span");
            heading.className = "citations-heading";
            heading.textContent = "Sources:";
            citBar.appendChild(heading);

            data.citations.forEach((c) => {
                const pill = document.createElement("span");
                pill.className = "citation-pill";
                pill.innerHTML = `<strong>${escapeHtml(c.doc_id)} (${escapeHtml(c.revision)})</strong> &bull; ${escapeHtml(c.section_number)} &bull; p.${escapeHtml(c.page_number)}`;
                citBar.appendChild(pill);
            });

            card.appendChild(citBar);
        }

        row.appendChild(card);
        chatFeed.appendChild(row);
    }

    function appendErrorBubble(message) {
        const row = document.createElement("div");
        row.className = "msg-row assistant";

        const card = document.createElement("div");
        card.className = "assistant-card";

        const body = document.createElement("div");
        body.className = "assistant-body assistant-error";
        body.textContent = message;

        card.appendChild(body);
        row.appendChild(card);
        chatFeed.appendChild(row);
    }

    function formatMarkdown(text) {
        if (!text) return "";
        let html = escapeHtml(text);

        // Inline code
        html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
        // Bold
        html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
        // Italics
        html = html.replace(/\*(.*?)\*/g, "<em>$1</em>");

        // Line-by-line block formatting for clean lists
        const lines = html.split("\n");
        const out = [];
        let inUl = false;
        let inOl = false;

        for (const rawLine of lines) {
            const ulMatch = rawLine.match(/^\s*[-*]\s+(.*)$/);
            const olMatch = rawLine.match(/^\s*(\d+)\.\s+(.*)$/);

            if (ulMatch) {
                if (inOl) { out.push("</ol>"); inOl = false; }
                if (!inUl) { out.push("<ul>"); inUl = true; }
                out.push(`<li>${ulMatch[1]}</li>`);
            } else if (olMatch) {
                if (inUl) { out.push("</ul>"); inUl = false; }
                if (!inOl) { out.push("<ol>"); inOl = true; }
                out.push(`<li>${olMatch[2]}</li>`);
            } else {
                if (inUl) { out.push("</ul>"); inUl = false; }
                if (inOl) { out.push("</ol>"); inOl = false; }
                if (rawLine.trim() === "") {
                    out.push("<br>");
                } else {
                    out.push(`${rawLine}<br>`);
                }
            }
        }
        if (inUl) out.push("</ul>");
        if (inOl) out.push("</ol>");

        return out.join("").replace(/(<br>)+$/g, "");
    }

    function escapeHtml(value) {
        const entityMap = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };
        return String(value).replace(/[&<>"']/g, (s) => entityMap[s]);
    }

    // Voice Input (Speech to Text)
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
        const recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.lang = "en-US";

        let recognizing = false;

        voiceBtn.addEventListener("click", () => {
            if (recognizing) {
                recognition.stop();
                return;
            }
            try {
                recognition.start();
                recognizing = true;
                voiceBtn.classList.add("active");
                voiceStatus.classList.remove("hidden");
            } catch (err) {
                console.error("Speech recognition error:", err);
            }
        });

        recognition.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            questionInput.value = transcript;
            autoResize();
            handleSend();
        };

        recognition.onend = () => {
            recognizing = false;
            voiceBtn.classList.remove("active");
            voiceStatus.classList.add("hidden");
        };
    } else {
        voiceBtn.style.display = "none";
    }
});
