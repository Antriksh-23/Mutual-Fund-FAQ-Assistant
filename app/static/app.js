/* Minimal Zero-PII Frontend Controller (`app/static/app.js`)
 * Strictly stateless in-memory browser-tab session:
 *   - Zero persistent web storage or cookies
 *   - Dynamic bootstrap from GET /api/config
 *   - Safe DOM rendering via textContent only
 */
(function () {
  "use strict";

  const ROUTE_BADGE_MAP = {
    FACTUAL_SCHEME: { label: "Verified Official Fact", cls: "factual" },
    FACTUAL_REGULATORY_PROCESS: { label: "Official Rule / Process", cls: "factual" },
    ADVISORY: { label: "Facts-Only Policy Notice", cls: "policy" },
    PERFORMANCE: { label: "Official Factsheet Disclosure", cls: "policy" },
    OUT_OF_SCOPE: { label: "Supported Scope Notice", cls: "policy" },
    PII_BLOCKED: { label: "Privacy Notice — Input Discarded", cls: "pii" },
  };

  const MAX_QUERY_LEN = 1000;

  const disclaimerEl = document.getElementById("disclaimer-text");
  const corpusAsOfEl = document.getElementById("corpus-as-of");
  const welcomeEl = document.getElementById("welcome-message");
  const schemesListEl = document.getElementById("supported-schemes-list");
  const exampleChipsEl = document.getElementById("example-chips");
  const chatThreadEl = document.getElementById("chat-thread");
  const emptyStateEl = document.getElementById("empty-state");
  const chatFormEl = document.getElementById("chat-form");
  const queryInputEl = document.getElementById("query-input");
  const sendBtnEl = document.getElementById("send-btn");
  const clearBtnEl = document.getElementById("clear-btn");
  const charCounterEl = document.getElementById("char-counter");

  let isSubmitting = false;

  function updateCharCounter() {
    if (!queryInputEl || !charCounterEl) return;
    const len = queryInputEl.value.length;
    charCounterEl.textContent = len + " / " + MAX_QUERY_LEN;
  }

  function setBusyState(busy) {
    isSubmitting = busy;
    if (sendBtnEl) {
      sendBtnEl.disabled = busy;
      sendBtnEl.textContent = busy ? "Sending..." : "Send";
    }
    if (queryInputEl) {
      queryInputEl.disabled = busy;
    }
    if (exampleChipsEl) {
      const chips = exampleChipsEl.querySelectorAll("button.example-chip");
      chips.forEach(function (btn) {
        btn.disabled = busy;
      });
    }
  }

  function removeEmptyState() {
    if (emptyStateEl && emptyStateEl.parentNode === chatThreadEl) {
      chatThreadEl.removeChild(emptyStateEl);
    }
    if (clearBtnEl) {
      clearBtnEl.hidden = false;
    }
  }

  function extractHostnameSafe(urlStr) {
    try {
      return new URL(urlStr).hostname.replace(/^www\./i, "");
    } catch (_err) {
      return "";
    }
  }

  function formatShortSchemeTag(canonicalName) {
    return canonicalName
      .replace(/\s*-\s*Direct Plan\s*-\s*Growth$/i, " (Direct-Growth)")
      .replace(/Fund of Fund/i, "FoF");
  }

  function renderExampleChips(questions) {
    if (!exampleChipsEl || !Array.isArray(questions) || questions.length === 0) {
      return;
    }
    const buttons = questions.slice(0, 3).map(function (qText) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-chip";
      btn.dataset.question = qText;
      btn.textContent = qText;
      btn.addEventListener("click", function () {
        if (isSubmitting) return;
        if (queryInputEl) {
          queryInputEl.value = qText;
          updateCharCounter();
        }
        submitQuery(qText);
      });
      return btn;
    });
    exampleChipsEl.replaceChildren.apply(exampleChipsEl, buttons);
  }

  function bindExistingChips() {
    if (!exampleChipsEl) return;
    const existing = exampleChipsEl.querySelectorAll("button.example-chip");
    existing.forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (isSubmitting) return;
        const qText = btn.dataset.question || btn.textContent || "";
        const trimmed = qText.trim();
        if (!trimmed) return;
        if (queryInputEl) {
          queryInputEl.value = trimmed;
          updateCharCounter();
        }
        submitQuery(trimmed);
      });
    });
  }

  async function hydrateConfig() {
    try {
      const resp = await fetch("/api/config", {
        method: "GET",
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!resp.ok) return;
      const cfg = await resp.json();

      if (disclaimerEl && typeof cfg.disclaimer === "string" && cfg.disclaimer.trim()) {
        disclaimerEl.textContent = cfg.disclaimer.trim();
      }
      if (corpusAsOfEl && typeof cfg.corpus_as_of === "string" && cfg.corpus_as_of.trim()) {
        corpusAsOfEl.textContent = cfg.corpus_as_of.trim();
      }
      if (welcomeEl && typeof cfg.welcome_message === "string" && cfg.welcome_message.trim()) {
        welcomeEl.textContent = cfg.welcome_message.trim();
      }
      if (schemesListEl && Array.isArray(cfg.supported_schemes) && cfg.supported_schemes.length > 0) {
        const items = cfg.supported_schemes.map(function (scheme) {
          const li = document.createElement("li");
          li.className = "scheme-tag";
          li.textContent = formatShortSchemeTag(scheme.canonical_name || scheme.scheme_id || "");
          return li;
        });
        schemesListEl.replaceChildren.apply(schemesListEl, items);
      }
      if (Array.isArray(cfg.example_questions) && cfg.example_questions.length === 3) {
        renderExampleChips(cfg.example_questions);
      }
    } catch (_err) {
      // Static fallback markup remains interactive if config fetch fails briefly
    }
  }

  function createLoadingCard() {
    const card = document.createElement("div");
    card.className = "loading-card";
    card.setAttribute("aria-busy", "true");

    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");

    const label = document.createElement("span");
    label.textContent = "Checking official HDFC AMC, AMFI, and SEBI sources...";

    card.appendChild(spinner);
    card.appendChild(label);
    return card;
  }

  function createAssistantCard(data) {
    const card = document.createElement("article");
    card.className = "assistant-card";

    const routeInfo = ROUTE_BADGE_MAP[data.route] || {
      label: "Official Response",
      cls: "factual",
    };
    const badge = document.createElement("span");
    badge.className = "route-badge " + routeInfo.cls;
    badge.textContent = routeInfo.label;
    card.appendChild(badge);

    const prose = document.createElement("p");
    prose.className = "answer-prose";
    const sentences = Array.isArray(data.answer_sentences) ? data.answer_sentences : [];
    prose.textContent = sentences.join(" ");
    card.appendChild(prose);

    const citationBox = document.createElement("div");
    citationBox.className = "citation-box";

    const citationLine = document.createElement("div");
    citationLine.className = "citation-line";

    const prefix = document.createElement("span");
    prefix.className = "citation-prefix";
    prefix.textContent = "Source:";

    const anchor = document.createElement("a");
    anchor.className = "citation-link";
    anchor.href = data.citation_url;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";
    anchor.textContent = data.citation_label || data.citation_url;

    citationLine.appendChild(prefix);
    citationLine.appendChild(anchor);

    const host = extractHostnameSafe(data.citation_url);
    if (host) {
      const domainBadge = document.createElement("span");
      domainBadge.className = "citation-domain";
      domainBadge.textContent = host;
      citationLine.appendChild(domainBadge);
    }

    const freshness = document.createElement("p");
    freshness.className = "freshness-footer";
    freshness.textContent = "Last updated from sources: " + data.last_updated;

    citationBox.appendChild(citationLine);
    citationBox.appendChild(freshness);
    card.appendChild(citationBox);

    return card;
  }

  function createErrorCard(messageText) {
    const card = document.createElement("article");
    card.className = "assistant-card is-error";
    card.setAttribute("role", "alert");

    const badge = document.createElement("span");
    badge.className = "route-badge pii";
    badge.textContent = "Request Notice";

    const msg = document.createElement("p");
    msg.className = "answer-prose";
    msg.textContent = messageText;

    card.appendChild(badge);
    card.appendChild(msg);
    return card;
  }

  function scrollToBottom(element) {
    if (element && typeof element.scrollIntoView === "function") {
      element.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  async function submitQuery(rawText) {
    const query = (rawText || "").trim();
    if (!query || isSubmitting) return;

    if (query.length > MAX_QUERY_LEN) {
      removeEmptyState();
      const errCard = createErrorCard(
        "Please keep your question under 1,000 characters and avoid sharing personal details."
      );
      chatThreadEl.appendChild(errCard);
      scrollToBottom(errCard);
      return;
    }

    removeEmptyState();

    // Clear input immediately on dispatch so no sensitive draft lingers in the field
    if (queryInputEl) {
      queryInputEl.value = "";
      updateCharCounter();
    }

    const turnGroup = document.createElement("div");
    turnGroup.className = "turn-group";

    const userBubble = document.createElement("div");
    userBubble.className = "user-bubble";
    userBubble.textContent = query;

    const loadingCard = createLoadingCard();
    turnGroup.appendChild(userBubble);
    turnGroup.appendChild(loadingCard);
    chatThreadEl.appendChild(turnGroup);
    scrollToBottom(loadingCard);

    setBusyState(true);

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        cache: "no-store",
        body: JSON.stringify({ query: query }),
      });

      if (!resp.ok) {
        let safeMsg =
          "The FAQ assistant could not process that request right now. Please try again without entering any personal information.";
        if (resp.status === 503) {
          safeMsg =
            "The verified mutual fund corpus snapshot is currently unavailable. Please verify server health and try again.";
        } else if (resp.status === 422) {
          safeMsg =
            "Please enter a non-empty question under 1,000 characters without personal details.";
        }
        turnGroup.replaceChild(createErrorCard(safeMsg), loadingCard);
        scrollToBottom(turnGroup);
        return;
      }

      const data = await resp.json();
      if (data.route === "PII_BLOCKED") {
        userBubble.className = "user-bubble redacted";
        userBubble.textContent = "[Input redacted — personal or sensitive details are never stored]";
      }
      const assistantCard = createAssistantCard(data);
      turnGroup.replaceChild(assistantCard, loadingCard);
      scrollToBottom(assistantCard);
    } catch (_networkErr) {
      // Do not automatically retry network failures to avoid blindly resending PII-sensitive inputs
      const errCard = createErrorCard(
        "Network error reaching the FAQ server. Request was not retried automatically; please check your connection and try again."
      );
      turnGroup.replaceChild(errCard, loadingCard);
      scrollToBottom(errCard);
    } finally {
      setBusyState(false);
      if (queryInputEl) {
        queryInputEl.focus();
      }
    }
  }

  if (queryInputEl) {
    queryInputEl.addEventListener("input", updateCharCounter);
  }

  if (chatFormEl) {
    chatFormEl.addEventListener("submit", function (event) {
      event.preventDefault();
      if (!queryInputEl) return;
      submitQuery(queryInputEl.value);
    });
  }

  if (clearBtnEl) {
    clearBtnEl.addEventListener("click", function () {
      if (isSubmitting || !chatThreadEl) return;
      if (emptyStateEl) {
        chatThreadEl.replaceChildren(emptyStateEl);
      } else {
        chatThreadEl.replaceChildren();
      }
      clearBtnEl.hidden = true;
      if (queryInputEl) {
        queryInputEl.value = "";
        updateCharCounter();
        queryInputEl.focus();
      }
    });
  }

  bindExistingChips();
  updateCharCounter();
  hydrateConfig();
})();
