import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function ChatMessage({ message }) {
  const isUser = message.role === "user";
  const sources = !isUser && Array.isArray(message.sources) ? message.sources : [];

  return (
    <div className={`message ${isUser ? "user" : "assistant"} ${message.error ? "error" : ""}`}>
      {!isUser && <div className="avatar">🎓</div>}
      <div className="bubble">
        {isUser ? (
          message.content
        ) : (
          <>
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
            {sources.length > 0 && (
              <div className="message-sources">
                <span className="sources-label">Sources:</span>
                <div className="sources-list">
                  {sources.map((item, idx) => (
                    // BUG-22 fix: key is content-based, not index-based
                    <span key={`${item.source}-${item.section}`} className="source-pill">
                      {item.source}
                      {item.section ? ` · ${item.section}` : ""}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
      {isUser && <div className="avatar user-avatar">You</div>}
    </div>
  );
}
