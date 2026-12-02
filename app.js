(function () {
  "use strict";

  /* ---------- Catalogue (sample items: replace with your own data) ---------- */

  const ITEMS = [
    // Internships
    { type: "internship", title: "Data Analyst Intern", summary: "Clean datasets, write SQL queries, and build dashboards that help teams make decisions.", skills: ["SQL", "Excel", "Python", "Dashboards"], level: "Beginner", careers: ["data"], keywords: "data analysis sql excel dashboard reports insights business numbers" },
    { type: "internship", title: "Machine Learning Intern", summary: "Train and evaluate models on real datasets and help deploy them into a product.", skills: ["Python", "scikit-learn", "Model evaluation"], level: "Intermediate", careers: ["ml", "data"], keywords: "machine learning model training prediction classification python ai dataset" },
    { type: "internship", title: "Software Development Intern", summary: "Work on features for a web application, fix bugs, and write tests with a team.", skills: ["JavaScript", "Git", "APIs", "Testing"], level: "Beginner", careers: ["software", "web"], keywords: "software developer coding programming application features bugs team git api" },
    { type: "internship", title: "Web Development Intern", summary: "Build and improve responsive web pages and components for a company website.", skills: ["HTML", "CSS", "JavaScript", "Responsive design"], level: "Beginner", careers: ["web", "design"], keywords: "web website frontend html css javascript responsive pages layout design" },
    { type: "internship", title: "Cybersecurity Intern", summary: "Monitor alerts, review suspicious activity, and help document security incidents.", skills: ["Networking", "Linux", "Security basics"], level: "Intermediate", careers: ["cyber"], keywords: "security cybersecurity threat alerts network monitoring incident protection" },
    { type: "internship", title: "Cloud Support Intern", summary: "Help set up cloud services, troubleshoot deployments, and automate routine tasks.", skills: ["Linux", "Networking", "Cloud basics", "Scripting"], level: "Beginner", careers: ["cloud"], keywords: "cloud devops deployment server infrastructure automation linux support" },

    // Projects
    { type: "project", title: "Personal Budget Planner", summary: "A web app to track income and spending, set monthly limits, and show simple charts.", skills: ["JavaScript", "HTML", "CSS", "Charts"], level: "Beginner", careers: ["web", "product"], keywords: "budget money spending finance tracker charts personal planner expenses" },
    { type: "project", title: "Job Application Tracker", summary: "A tool to log applications, track their status, and get reminders for follow-ups.", skills: ["JavaScript", "Data storage", "UI design"], level: "Beginner", careers: ["web", "product", "software"], keywords: "job application tracker status reminders deadlines career interviews organize" },
    { type: "project", title: "Customer Churn Prediction", summary: "A model that predicts which customers are likely to leave, with the key reasons explained.", skills: ["Python", "pandas", "Classification", "Feature importance"], level: "Intermediate", careers: ["data", "ml"], keywords: "customer churn prediction model classification business retention data python" },
    { type: "project", title: "Study Group Matcher", summary: "A matching tool that pairs students for study groups based on courses and availability.", skills: ["Python", "Matching algorithms", "Data cleaning"], level: "Intermediate", careers: ["software", "ml"], keywords: "study group students matching courses availability recommendation peers" },
    { type: "project", title: "Secure Password Checker", summary: "A tool that scores password strength and checks against common patterns.", skills: ["Python", "Security basics", "Input validation"], level: "Beginner", careers: ["cyber", "software"], keywords: "password security strength checker validation protection login safety" },
    { type: "project", title: "Cloud-Hosted Portfolio API", summary: "A small API that serves project data to a portfolio site, deployed on a cloud platform.", skills: ["Node.js", "REST APIs", "Cloud deployment"], level: "Advanced", careers: ["cloud", "software", "web"], keywords: "api cloud server deployment backend rest portfolio hosting node" },

    // Learning resources
    { type: "resource", title: "Python for Beginners (free online course)", summary: "Covers variables, loops, functions, and working with files. A good first step for data and AI roles.", skills: ["Python"], level: "Beginner", careers: ["data", "ml", "software", "cyber"], keywords: "python programming basics variables loops functions course beginner learn" },
    { type: "resource", title: "SQL Practice Exercises", summary: "Hands-on queries for filtering, joining, and summarizing data, with instant feedback.", skills: ["SQL"], level: "Beginner", careers: ["data", "product"], keywords: "sql database query join filter data practice exercises tables" },
    { type: "resource", title: "Machine Learning Fundamentals", summary: "Covers regression, classification, and model evaluation, with worked examples in Python.", skills: ["Machine learning", "scikit-learn"], level: "Intermediate", careers: ["ml", "data"], keywords: "machine learning regression classification evaluation models course python fundamentals" },
    { type: "resource", title: "Git and GitHub Basics", summary: "Learn to track changes, create branches, and publish projects so recruiters can see your work.", skills: ["Git", "GitHub"], level: "Beginner", careers: ["software", "web", "data", "ml"], keywords: "git github version control branches commit repository collaboration basics" },
    { type: "resource", title: "HTML and CSS Crash Course", summary: "Build your first web pages with layout, styling, and responsive design principles.", skills: ["HTML", "CSS"], level: "Beginner", careers: ["web", "design"], keywords: "html css web pages layout styling responsive frontend basics course design" },
    { type: "resource", title: "Networking and Security Fundamentals", summary: "Explains how networks work, common threats, and basic defenses, for people starting in security.", skills: ["Networking", "Security basics"], level: "Beginner", careers: ["cyber", "cloud"], keywords: "networking security fundamentals threats firewall tcp dns protection basics guide" }
  ];

  const TYPES = ["internship", "project", "resource"];

  const GOAL_WORDS = {
    data: "data analysis statistics insights",
    ml: "machine learning model prediction ai",
    software: "software programming development application",
    web: "web development frontend javascript website",
    cyber: "security cybersecurity threat protection",
    cloud: "cloud devops deployment infrastructure server",
    design: "design user experience research interface",
    product: "product users metrics strategy"
  };

  const STOP_WORDS = new Set([
    "the", "and", "for", "with", "a", "an", "of", "to", "in", "on", "is", "are", "be", "or",
    "as", "at", "by", "from", "that", "this", "it", "we", "you", "your", "our", "will", "can",
    "using", "use", "have", "has", "etc", "who", "what", "how", "about", "into", "their", "they",
    "e", "g", "eg", "i", "me", "my", "like", "love", "enjoy", "interested", "want", "good",
    "course", "guide", "basics"
  ]);

  /* ---------- ENGINE: text processing, TF-IDF, cosine similarity ---------- */

  const displayForm = {};

  function tokenize(text) {
    const words = (text || "").toLowerCase().match(/[a-z][a-z0-9+#]+/g) || [];
    return words
      .filter(function (w) { return !STOP_WORDS.has(w); })
      .map(function (w) {
        const stem = (w.length > 4 && w.endsWith("s") && !w.endsWith("ss")) ? w.slice(0, -1) : w;
        if (!displayForm[stem]) displayForm[stem] = w;
        return stem;
      });
  }

  function readable(stem) {
    return displayForm[stem] || stem;
  }

  function tfidfVectors(docs) {
    const tokenized = docs.map(tokenize);
    const total = docs.length;
    const docFreq = {};
    tokenized.forEach(function (tokens) {
      new Set(tokens).forEach(function (t) { docFreq[t] = (docFreq[t] || 0) + 1; });
    });
    return tokenized.map(function (tokens) {
      const counts = {};
      tokens.forEach(function (t) { counts[t] = (counts[t] || 0) + 1; });
      const length = tokens.length || 1;
      const vector = {};
      Object.keys(counts).forEach(function (t) {
        const tf = counts[t] / length;
        const idf = Math.log((1 + total) / (1 + docFreq[t])) + 1;
        vector[t] = tf * idf;
      });
      return vector;
    });
  }

  function cosineSimilarity(a, b) {
    let dot = 0, normA = 0, normB = 0;
    Object.keys(a).forEach(function (k) {
      normA += a[k] * a[k];
      if (b[k]) dot += a[k] * b[k];
    });
    Object.keys(b).forEach(function (k) { normB += b[k] * b[k]; });
    if (!normA || !normB) return 0;
    return dot / Math.sqrt(normA * normB);
  }

  // Returns the top matches for each type (internship, project, resource).
  function recommend(input) {
    const goalWords = input.goal ? GOAL_WORDS[input.goal] : "";
    const query = [input.skills, input.interests, goalWords].join(" ");
    const queryWords = new Set(tokenize(query));

    if (queryWords.size === 0 && !input.goal) {
      return { error: "Please enter at least one skill or interest, or choose a career goal." };
    }

    const pool = ITEMS.filter(function (item) {
      return input.level === "any" || !input.level || item.level === input.level;
    });

    const docs = pool.map(function (item) {
      return item.title + " " + item.summary + " " + item.keywords + " " + item.skills.join(" ");
    });
    docs.push(query);
    const vectors = tfidfVectors(docs);
    const queryVector = vectors[vectors.length - 1];

    const scored = pool.map(function (item, i) {
      const similarity = cosineSimilarity(queryVector, vectors[i]);
      const careerMatch = Boolean(input.goal) && item.careers.indexOf(input.goal) !== -1;
      const score = Math.min(100, Math.round(similarity * 85 + (careerMatch ? 15 : 0)));
      const itemWords = new Set(tokenize(docs[i]));
      const matched = Array.from(queryWords).filter(function (w) { return itemWords.has(w); });
      return { item: item, score: score, matched: matched.slice(0, 6), careerMatch: careerMatch };
    });

    const groups = {};
    TYPES.forEach(function (type) {
      groups[type] = scored
        .filter(function (r) { return r.item.type === type && r.score >= 5; })
        .sort(function (a, b) { return b.score - a.score; })
        .slice(0, 3);
    });

    const total = TYPES.reduce(function (n, t) { return n + groups[t].length; }, 0);
    if (total === 0) {
      return { error: "No close matches found. Try adding more specific skills or interests." };
    }
    return { groups: groups };
  }

  /* ---------- UI ---------- */

  const form = document.getElementById("rec-form");
  const errorEl = document.getElementById("form-error");
  const resultsSection = document.getElementById("results");
  const againBtn = document.getElementById("again-btn");

  function makeChip(text, className) {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = text;
    return span;
  }

  function renderList(container, results) {
    container.innerHTML = "";
    if (results.length === 0) {
      const empty = document.createElement("p");
      empty.className = "results-note";
      empty.textContent = "No close matches in this category. Try broadening your interests.";
      container.appendChild(empty);
      return;
    }

    results.forEach(function (r) {
      const card = document.createElement("article");
      card.className = "topic-card";

      const top = document.createElement("div");
      top.className = "topic-top";
      const title = document.createElement("div");
      title.className = "topic-title";
      title.textContent = r.item.title;
      const score = document.createElement("span");
      score.className = "topic-score";
      score.textContent = r.score + "% match";
      top.appendChild(title);
      top.appendChild(score);

      const summary = document.createElement("p");
      summary.className = "topic-summary";
      summary.textContent = r.item.summary;

      const skills = document.createElement("div");
      skills.className = "topic-meta";
      const label = document.createElement("strong");
      label.textContent = "Skills: ";
      skills.appendChild(label);
      skills.appendChild(document.createTextNode(r.item.skills.join(", ")));

      const level = document.createElement("div");
      level.className = "topic-meta";
      const levelLabel = document.createElement("strong");
      levelLabel.textContent = "Level: ";
      level.appendChild(levelLabel);
      level.appendChild(document.createTextNode(r.item.level));

      const chips = document.createElement("div");
      chips.className = "chips";
      if (r.careerMatch) chips.appendChild(makeChip("Fits your career goal", "chip match"));
      r.matched.forEach(function (w) { chips.appendChild(makeChip(readable(w), "chip")); });

      card.appendChild(top);
      card.appendChild(summary);
      card.appendChild(skills);
      card.appendChild(level);
      if (chips.childNodes.length) card.appendChild(chips);

      container.appendChild(card);
    });
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    errorEl.textContent = "";

    const input = {
      skills: document.getElementById("skills").value.trim(),
      interests: document.getElementById("interests").value.trim(),
      goal: document.getElementById("goal").value,
      level: document.getElementById("level").value
    };

    const outcome = recommend(input);
    if (outcome.error) {
      errorEl.textContent = outcome.error;
      resultsSection.hidden = true;
      return;
    }

    renderList(document.getElementById("list-internship"), outcome.groups.internship);
    renderList(document.getElementById("list-project"), outcome.groups.project);
    renderList(document.getElementById("list-resource"), outcome.groups.resource);

    form.closest(".panel").hidden = true;
    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  againBtn.addEventListener("click", function () {
    resultsSection.hidden = true;
    form.closest(".panel").hidden = false;
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
})();
