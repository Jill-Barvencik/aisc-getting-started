import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './Chatbot.css';

const Chatbot = () => {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: "Hello! I'm an AI assistant powered by Ollama running locally. Ask me anything!" }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isConnected, setIsConnected] = useState(false);
  const messagesEndRef = useRef(null);

  // Backend-URL (Trailing Slash entfernen, Fallback auf localhost)
  const backendUrl = (process.env.REACT_APP_BACKEND_URL || 'http://localhost:8000').replace(/\/+$/, '');

  useEffect(() => {
    let alive = true;

    const run = async () => {
      await checkConnection(); // erster Check sofort
      // optional: alle 10s erneut prüfen
      const id = setInterval(() => {
        if (alive) checkConnection();
      }, 10000);
      return () => clearInterval(id);
    };

    run();
    // eslint-disable-next-line
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

 const checkConnection = async () => {
  try {
    const res = await axios.get(`${backendUrl}/health`, { timeout: 5000 });

    // Tolerant parsen: "healthy" als String ODER Objekt mit status/ok
    let healthy = false;
    const d = res.data;

    if (typeof d === 'string') {
      healthy = d.toLowerCase().includes('healthy') || d.toLowerCase() === 'ok';
    } else if (d && typeof d === 'object') {
      healthy = d.status === 'healthy' || d.ok === true;
    }

    if (!healthy) {
      console.warn('[health] Unerwartetes Payload-Format:', d);
    }
    setIsConnected(healthy);
  } catch (err) {
    console.warn('[health] Request fehlgeschlagen:', err?.message || err);
    setIsConnected(false);
  }
};


  const sendMessage = async () => {
    if (!input.trim() || isLoading) return;
    const prompt = input.trim();

    // user message in den Verlauf
    setMessages(prev => [...prev, { role: 'user', content: prompt }]);
    setInput('');
    setIsLoading(true);

    try {
      const res = await axios.post(`${backendUrl}/generate`, { prompt }, { timeout: 60000 });
      if (res.data?.error) throw new Error(res.data.error);

      const { responses = [], selected_index = null } = res.data;

      // Kandidaten als eigene Chat-Bubble (Teil des Verlaufs)
      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          type: 'candidates',
          prompt: res.data.prompt || prompt,
          modelPreferredIndex: selected_index,
          selectedIndex: null,         // vom User (noch nicht gewählt)
          responses                    // [{text, score, seed}]
        }
      ]);
    } catch (e) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Sorry, error while generating responses.' }]);
    } finally {
      setIsLoading(false);
    }
  };

  // Klick in einer Kandidaten-Bubble
  const onCandidateClick = async (messageIdx, choiceIdx) => {
    setMessages(prev => {
      const next = [...prev];
      const m = { ...next[messageIdx] };
      if (m.type !== 'candidates') return prev;
      m.selectedIndex = choiceIdx; // User-Auswahl setzen (Scores werden sichtbar)
      next[messageIdx] = m;
      return next;
    });

    try {
      // Safety: aktuellen Stand aus setState-Callback nicht sicher verfügbar → erneut lesen
      const current = (() => {
        const m = messages[messageIdx];
        return m && m.type === 'candidates' ? m : null;
      })();

      const prompt = current?.prompt ?? '';
      const responses = current?.responses ?? [];

      if (prompt && responses.length === 3) {
        await axios.post(`${backendUrl}/feedback`, {
          prompt,
          responses,
          selected_index: choiceIdx
        }, { timeout: 15000 });

        setMessages(prev => [...prev, { role: 'assistant', content: 'Danke für dein Feedback!' }]);
      }
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Feedback konnte nicht gespeichert werden.' }]);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const clearChat = () => {
    setMessages([
      { role: 'assistant', content: "Hello! I'm an AI assistant powered by Ollama running locally. Ask me anything!" }
    ]);
  };

  // Deko-Logik für Karten
  const borderForCard = (showScores, idx, userIdx, modelIdx) => {
    const isUser = idx === userIdx;
    const isModel = idx === modelIdx;

    if (showScores && isUser && isModel) {
      return { border: '2px solid #7e57c2', boxShadow: '0 0 0 3px #7e57c233', background: '#f6f0ff' };
    }
    if (showScores && isUser) {
      return { border: '2px solid #1976d2', boxShadow: '0 0 0 3px #1976d233', background: '#e3f2fd' };
    }
    if (showScores && isModel) {
      return { border: '2px solid #2e7d32', boxShadow: '0 0 0 3px #2e7d3233', background: '#e8f5e9' };
    }
    return { border: '2px solid #ddd', background: '#fff' };
  };

  return (
    <div className="chatbot-container">
      <div className="chatbot-header">
        <h2>AI Chat Interface</h2>
        <div className="connection-status">
          <span className={`status-indicator ${isConnected ? 'connected' : 'disconnected'}`}>●</span>
          <span>{isConnected ? 'Connected to Backend' : 'Backend Disconnected'}</span>
          <button onClick={checkConnection} className="refresh-btn">🔄</button>
          <button onClick={clearChat} className="clear-btn">🗑️ Clear</button>
        </div>
      </div>

      <div className="messages-container">
        {messages.map((m, i) => {
          // Normale Chat-Nachricht
          if (!m.type) {
            return (
              <div key={i} className={`message ${m.role}`}>
                <div className="message-role">{m.role === 'user' ? '👤' : '🤖'}</div>
                <div className="message-content">{m.content}</div>
              </div>
            );
          }

          // Kandidaten-Bubble als Teil des Verlaufs
          if (m.type === 'candidates') {
            const showScores = m.selectedIndex !== null;
            return (
              <div key={i} className="message assistant">
                <div className="message-role">🤖</div>
                <div className="message-content" style={{ width: '100%' }}>
                  <h3 style={{ marginTop: 0, marginBottom: 8 }}>Wähle die beste Antwort</h3>

                  {showScores && (
                    <div style={{ fontSize: 12, marginBottom: 8 }}>
                      <span style={{ padding: '2px 6px', border: '2px solid #1976d2', borderRadius: 8, marginRight: 8 }}>User-Auswahl</span>
                      <span style={{ padding: '2px 6px', border: '2px solid #2e7d32', borderRadius: 8, marginRight: 8 }}>Modell-Präferenz</span>
                      <span style={{ padding: '2px 6px', border: '2px solid #7e57c2', borderRadius: 8 }}>Beide</span>
                    </div>
                  )}

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 12 }}>
                    {m.responses.map((c, idx) => {
                      const decorations = borderForCard(showScores, idx, m.selectedIndex, m.modelPreferredIndex);
                      return (
                        <button
                          key={idx}
                          onClick={() => onCandidateClick(i, idx)}
                          style={{
                            textAlign: 'left',
                            borderRadius: 12,
                            padding: 12,
                            cursor: 'pointer',
                            ...decorations
                          }}
                        >
                          {showScores && (
                            <div style={{ fontWeight: 700, marginBottom: 8 }}>
                              Score: {typeof c.score === 'number' ? c.score.toFixed(3) : c.score}
                            </div>
                          )}
                          <div style={{ whiteSpace: 'pre-wrap' }}>{c.text}</div>
                          <div style={{ marginTop: 8, fontSize: 12, color: '#666' }}>
                            seed: {c.seed ?? '—'}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            );
          }

          return null;
        })}

        {isLoading && (
          <div className="message assistant">
            <div className="message-role">🤖</div>
            <div className="message-content">
              <div className="typing-indicator"><span></span><span></span><span></span></div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <div className="input-container">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="Type your message here... (Press Enter to send)"
          disabled={isLoading || !isConnected}
          rows="3"
        />
        <button
          onClick={sendMessage}
          disabled={isLoading || !isConnected || !input.trim()}
          className="send-btn"
        >
          {isLoading ? '⏳' : '📤'}
        </button>
      </div>
    </div>
  );
};

export default Chatbot;
