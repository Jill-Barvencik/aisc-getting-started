import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import './Chatbot.css';

const Chatbot = () => {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        "Hello! I'm an AI assistant running locally. Ask me anything!"
    }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  const [connState, setConnState] = useState('connecting');

  const messagesEndRef = useRef(null);

  const readyAbortRef = useRef(null);
  const healthAbortRef = useRef(null);
  const healthIntervalRef = useRef(null);
  const failCountRef = useRef(0);

  const backendUrl = 'http://127.0.0.1:8000';

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const healthOnce = async (timeoutMs = 6000) => {
    if (healthAbortRef.current) healthAbortRef.current.abort();
    const ctrl = new AbortController();
    healthAbortRef.current = ctrl;

    const res = await axios.get(`${backendUrl}/health`, {
      timeout: timeoutMs,
      signal: ctrl.signal,
      validateStatus: (s) => s >= 200 && s < 500
    });
    const d = res.data;
    const healthy =
      (typeof d === 'string' &&
        (d.toLowerCase().includes('healthy') || d.toLowerCase() === 'ok')) ||
      (d && typeof d === 'object' && (d.status === 'healthy' || d.ok === true));
    if (!healthy) throw new Error('Health payload not healthy');
    return true;
  };

  const readyOnce = async (timeoutMs = 6000) => {
    if (readyAbortRef.current) readyAbortRef.current.abort();
    const ctrl = new AbortController();
    readyAbortRef.current = ctrl;

    const res = await axios.get(`${backendUrl}/ready`, {
      timeout: timeoutMs,
      signal: ctrl.signal,
      validateStatus: (s) => s >= 200 && s < 500
    });
    if (!res?.data || res.data.ready !== true) {
      throw new Error(res?.data?.detail || 'not ready');
    }
    return true;
  };

  useEffect(() => {
    let mounted = true;

    const start = async () => {
      setConnState('connecting');

      while (mounted) {
        try {
          await readyOnce(6000);
          if (!mounted) return;
          setConnState('connected');
          failCountRef.current = 0;
          break;
        } catch (e) {
          if (e?.name === 'CanceledError' || e?.code === 'ERR_CANCELED') {
            await sleep(300);
          } else {
            await sleep(1500);
          }
        }
      }

      if (!mounted) return;

      if (healthIntervalRef.current) clearInterval(healthIntervalRef.current);
      healthIntervalRef.current = setInterval(async () => {
        try {
          await healthOnce(6000);
          failCountRef.current = 0;
          if (mounted && connState !== 'connected') setConnState('connected');
        } catch (e) {
          if (!mounted) return;
          if (e?.name === 'CanceledError' || e?.code === 'ERR_CANCELED') return;
          failCountRef.current += 1;
          if (failCountRef.current >= 3) {
            setConnState('disconnected');
          }
        }
      }, 15000);
    };

    start();

    return () => {
      mounted = false;
      if (readyAbortRef.current) readyAbortRef.current.abort();
      if (healthAbortRef.current) healthAbortRef.current.abort();
      if (healthIntervalRef.current) clearInterval(healthIntervalRef.current);
    };
  }, []);

  const manualCheck = async () => {
    try {
      if (connState === 'connecting') {
        await readyOnce(6000);
      } else {
        await healthOnce(6000);
      }
      failCountRef.current = 0;
      setConnState('connected');
    } catch (e) {
      if (e?.name === 'CanceledError' || e?.code === 'ERR_CANCELED') return;
      setConnState('disconnected');
    }
  };

  const sendMessage = async () => {
    if (!input.trim() || isLoading) return;

    const prompt = input.trim();
    const userMessage = { role: 'user', content: prompt };
    const newMessages = [...messages, userMessage];
    setMessages(newMessages);
    setInput('');
    setIsLoading(true);

    try {
      const res = await axios.post(`${backendUrl}/generate`, { prompt }, { timeout: 60000 });
      if (res.data?.error) throw new Error(res.data.error);

      const { responses = [], selected_index = null } = res.data;

      const candidatesBubble = {
        role: 'assistant',
        type: 'candidates',
        prompt: res.data.prompt || prompt,
        modelPreferredIndex: selected_index,
        selectedIndex: null,
        responses
      };

      setMessages([...newMessages, candidatesBubble]);
      setConnState('connected'); 
    } catch (error) {
      const errorMessage = {
        role: 'assistant',
        content:
          'Sorry, I encountered an error. Please make sure the backend is running and try again.'
      };
      setMessages([...newMessages, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const onCandidateClick = async (messageIdx, choiceIdx) => {
    setMessages((prev) => {
      const next = [...prev];
      const m = { ...next[messageIdx] };
      if (m.type !== 'candidates') return prev;
      m.selectedIndex = choiceIdx;
      next[messageIdx] = m;
      return next;
    });

    try {
      const current = (() => {
        const m = messages[messageIdx];
        return m && m.type === 'candidates' ? m : null;
      })();

      const prompt = current?.prompt ?? '';
      const responses = current?.responses ?? [];

      if (prompt && responses.length > 0) {
        await axios.post(
          `${backendUrl}/feedback`,
          { prompt, responses, selected_index: choiceIdx },
          { timeout: 15000 }
        );

        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            content:
              choiceIdx === -1
                ? 'Danke, dein Feedback wurde gespeichert (keine Antwort war gut).'
                : 'Danke für dein Feedback!'
          }
        ]);
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: 'Feedback konnte nicht gespeichert werden.' }
      ]);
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
      {
        role: 'assistant',
        content:
          "Hello! I'm an AI assistant powered by Ollama running locally. Ask me anything!"
      }
    ]);
  };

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
          <span
            className={`status-indicator ${
              connState === 'connected'
                ? 'connected'
                : connState === 'connecting'
                ? 'connecting'
                : 'disconnected'
            }`}
          >
            ●
          </span>
          <span>
            {connState === 'connecting'
              ? 'Connecting…'
              : connState === 'connected'
              ? 'Connected to Backend'
              : 'Backend Disconnected'}
          </span>
          <button onClick={manualCheck} className="refresh-btn">🔄</button>
          <button onClick={clearChat} className="clear-btn">🗑️ Clear</button>
        </div>
      </div>

      <div className="messages-container">
        {messages.map((message, index) => {
          if (!message.type) {
            return (
              <div key={index} className={`message ${message.role}`}>
                <div className="message-role">
                  {message.role === 'user' ? '👤' : '🤖'}
                </div>
                <div className="message-content">{message.content}</div>
              </div>
            );
          }

          if (message.type === 'candidates') {
            const showScores = message.selectedIndex !== null;
            return (
              <div key={index} className="message assistant">
                <div className="message-role">🤖</div>
                <div className="message-content" style={{ width: '100%' }}>
                  <h3 style={{ marginTop: 0, marginBottom: 8 }}>Wähle die beste Antwort</h3>

                  {showScores && (
                    <div style={{ fontSize: 12, marginBottom: 8 }}>
                      <span style={{ padding: '2px 6px', border: '2px solid #1976d2', borderRadius: 8, marginRight: 8 }}>
                        User-Auswahl
                      </span>
                      <span style={{ padding: '2px 6px', border: '2px solid #2e7d32', borderRadius: 8, marginRight: 8 }}>
                        Modell-Präferenz
                      </span>
                      <span style={{ padding: '2px 6px', border: '2px solid #7e57c2', borderRadius: 8 }}>
                        Beide
                      </span>
                    </div>
                  )}

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 12 }}>
                    {message.responses.map((c, idx) => {
                      const decorations = borderForCard(showScores, idx, message.selectedIndex, message.modelPreferredIndex);
                      return (
                        <button
                          key={idx}
                          onClick={() => onCandidateClick(index, idx)}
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

                  <div style={{ marginTop: 16 }}>
                    <button
                      onClick={() => onCandidateClick(index, -1)}
                      style={{
                        width: '100%',
                        padding: 12,
                        borderRadius: 12,
                        border: '2px solid #b71c1c',
                        background: '#ffebee',
                        cursor: 'pointer',
                        fontWeight: 600,
                        color: '#b71c1c'
                      }}
                    >
                      🚫 Keine Antwort ist gut
                    </button>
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
          onKeyPress={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } }}
          placeholder="Type your message here... (Press Enter to send)"
          disabled={isLoading || connState !== 'connected'}
          rows="3"
        />
        <button
          onClick={sendMessage}
          disabled={isLoading || connState !== 'connected' || !input.trim()}
          className="send-btn"
        >
          {isLoading ? '⏳' : '📤'}
        </button>
      </div>
    </div>
  );
};

export default Chatbot;
