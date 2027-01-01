import { useState, useRef, useEffect } from "react";
import ChatMessage from "./components/ChatMessage";
import ChatInput from "./components/ChatInput";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

const WELCOME_MESSAGE = {
  id: 0,
  role: "assistant",
  content:
    "Hi! I'm the CVR College assistant 🎓 Ask me anything about courses, faculty, placements, infrastructure, or admissions.",
};

const createSessionId = () =>
  typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

function App() {
  const [messages, setMessages] = useState([WELCOME_MESSAGE]);
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState(createSessionId);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async (text) => {
    const userMsg = { id: Date.now(), role: "user", content: text };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });

      if (!res.ok) throw new Error("Server error");

      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          content: data.answer,
          sources: Array.isArray(data.sources) ? data.sources : [],
        },
      ]);
    } catch (err) {
      // BUG-20 fix: log the actual error instead of silently swallowing it
      console.error("Chat request failed:", err);
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          content: "Sorry, something went wrong. Please try again.",
          error: true,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const resetChat = async () => {
    if (loading) return;
    // BUG-21 fix: generate new ID first, then fire DELETE with the old one,
    // so any subsequent sendMessage call uses the new ID immediately.
    const oldSessionId = sessionId;
    const newSessionId = createSessionId();
    setSessionId(newSessionId);
    setMessages([WELCOME_MESSAGE]);
    try {
      await fetch(`${API_BASE}/chat/${encodeURIComponent(oldSessionId)}`, {
        method: "DELETE",
      });
    } catch {
      // Ignore network errors when clearing backend history
    }
  };
  return (
    <div className="app">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-logo">
          <span className="logo-icon">🎓</span>
          <span className="logo-text">CVR Assistant</span>
        </div>
        <div className="sidebar-divider" />
        <p className="sidebar-hint">Ask me about:</p>
        <ul className="sidebar-topics">
          <li>📚 Courses &amp; Programs</li>
          <li>👨‍🏫 Faculty &amp; Staff</li>
          <li>💼 Placements</li>
          <li>🏛️ Infrastructure</li>
          <li>📞 Contact &amp; Transport</li>
          <li>ℹ️ About CVR</li>
        </ul>
        <div className="sidebar-footer">Powered by Groq + RAG</div>
      </aside>

      {/* Main chat area */}
      <main className="chat-area">
        <header className="chat-header">
          <h1>CVR College Chatbot</h1>
          <button
            type="button"
            className="new-chat-btn"
            onClick={resetChat}
            disabled={loading}
          >
            New Chat
          </button>
        </header>

        <div className="messages-container">
          {messages.map((msg) => (
            <ChatMessage key={msg.id} message={msg} />
          ))}
          {loading && <TypingIndicator />}
          <div ref={bottomRef} />
        </div>

        <ChatInput onSend={sendMessage} disabled={loading} />
      </main>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="message assistant">
      <div className="avatar">🎓</div>
      <div className="bubble typing">
        <span />
        <span />
        <span />
      </div>
    </div>
  );
}

export default App;
