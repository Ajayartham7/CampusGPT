import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function ChatMessage({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`message ${isUser ? "user" : "assistant"} ${message.error ? "error" : ""}`}>
      {!isUser && <div className="avatar">🎓</div>}
      <div className="bubble">
        {isUser ? (
          message.content
        ) : (
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
        )}
      </div>
      {isUser && <div className="avatar user-avatar">You</div>}
    </div>
  );
}
