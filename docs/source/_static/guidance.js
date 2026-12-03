/* SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
 *
 * SPDX-License-Identifier: MIT
 */
(() => {
  "use strict";

  // Prerequisites and task restrictions come from the documentation's TOML catalogue.
  // Preserve its three states: unknown answers never establish compatibility.
  function matchingWrapper(catalogue, profile) {
    return catalogue.wrappers.find(item => item.backend === profile.backend && item.tasks.includes(profile.task));
  }

  function evaluate(catalogue, profile) {
    const order = {compatible: 0, needs_information: 1, incompatible: 2};
    const approachOrder = {signal_mia: 0, learned_mia: 1, extraction: 2};
    const wrapper = matchingWrapper(catalogue, profile);
    const rawAnswer = key => {
      const fact = catalogue.facts[key];
      if (fact.showIf && profile.facts[fact.showIf] !== true) {
        return profile.facts[fact.showIf] === false ? false : undefined;
      }
      return wrapper && fact.wrapperMethods?.length && !wrapper.signals.includes(key)
        ? false : profile.facts[key];
    };
    return Object.entries(catalogue.attacks)
      .filter(([, spec]) => profile.families.includes(spec.family))
      .filter(([, spec]) => !spec.showIf || profile.facts[spec.showIf] === true)
      .map(([name, spec]) => {
        const dependencies = key => [key, ...(spec.conditionalRequires?.[key] || [])];
        const answer = key => {
          const values = dependencies(key).map(rawAnswer);
          return values.includes(false) ? false : values.every(value => value === true) ? true : undefined;
        };
        const unsupported = key => dependencies(key).some(item =>
          catalogue.facts[item].wrapperMethods?.length && !wrapper.signals.includes(item));
        const missing = [], unknown = [], wrapperMissing = [], requirements = [];
        if (!spec.tasks.includes(profile.task)) missing.push("task");
        const groups = [...spec.requires.map(key => [key]), ...spec.any_of];
        for (const group of groups) {
          if (wrapper && group.every(unsupported)) {
            wrapperMissing.push(group);
          }
          const status = group.some(key => answer(key) === true) ? "validated" :
            group.every(key => answer(key) === false) ? "not_validated" : "to_check";
          requirements.push({keys: group, status});
          if (status === "validated") continue;
          (status === "not_validated" ? missing : unknown).push(group);
        }
        if (!wrapper && groups.some(group => group.every(key => catalogue.facts[key].wrapperMethods?.length))) {
          unknown.push(["wrapper"]);
          requirements.push({keys: ["wrapper"], status: "to_check"});
        }
        return {name, ...spec, missing, unknown, wrapperMissing, requirements,
          status: missing.length ? "incompatible" : unknown.length ? "needs_information" : "compatible"};
      })
      .sort((a, b) => order[a.status] - order[b.status] ||
        approachOrder[a.approach] - approachOrder[b.approach] || a.cost - b.cost ||
        a.missing.length - b.missing.length || a.unknown.length - b.unknown.length ||
        a.family.localeCompare(b.family) || a.name.localeCompare(b.name));
  }

  function taskKeys(catalogue, backend) {
    return Object.keys(catalogue.tasks).filter(task => !backend || backend === "other" ||
      matchingWrapper(catalogue, {task, backend}));
  }

  function questionKeys(catalogue, task, answers = {}, backend) {
    const wrapper = matchingWrapper(catalogue, {task, backend});
    const supported = key => !wrapper || !catalogue.facts[key].wrapperMethods?.length || wrapper.signals.includes(key);
    const dependencies = (spec, key) => [key, ...(spec.conditionalRequires?.[key] || [])];
    const usable = (spec, key) => dependencies(spec, key).every(supported);
    const relevant = Object.values(catalogue.attacks).filter(spec => spec.tasks.includes(task) &&
      spec.requires.every(key => usable(spec, key)) && spec.any_of.every(group => group.some(key => usable(spec, key))));
    const required = new Set();
    for (const spec of relevant) {
      for (const key of [...spec.requires, ...spec.any_of.flat()].filter(key => usable(spec, key))) {
        for (const item of dependencies(spec, key)) required.add(item);
      }
    }
    for (const key of [...required]) {
      for (const related of catalogue.facts[key].related.filter(supported)) required.add(related);
    }
    for (const key of [...required]) {
      const parent = catalogue.facts[key].showIf;
      if (parent) required.add(parent);
    }
    const visible = key => required.has(key) &&
      (!catalogue.facts[key].showIf || answers[catalogue.facts[key].showIf] === true);
    return {
      resources: Object.keys(catalogue.facts).filter(key => visible(key) && catalogue.facts[key].group === "resources"),
      signals: [...required].filter(key => visible(key) && catalogue.facts[key].group === "signals"),
    };
  }

  // Export the same decision rules used by the browser for offline verification.
  if (typeof module !== "undefined" && module.exports) module.exports = {evaluate, questionKeys, taskKeys, matchingWrapper};
  if (typeof document === "undefined") return;
  const root = document.getElementById("paname-guidance");
  const embedded = document.getElementById("paname-guidance-data");
  if (!root || !embedded) return;
  const catalogue = JSON.parse(embedded.textContent);
  const state = {task: null, backend: null, facts: {}, step: 0};
  const taskLabels = catalogue.taskLabels;
  // User-facing explanations, deliberately separate from implementation names.
  const facts = Object.fromEntries(Object.entries(catalogue.facts).map(([key, fact]) => [key, [fact.label, fact.help]]));
  facts.wrapper = ["A compatible wrapper for your task and tool"];

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function link(text, href) {
    const node = element("a", text);
    node.href = href;
    return node;
  }
  function families() { return ["mia", "reconstruction", "discoverable_extraction"]; }
  function steps() {
    const stages = ["backend", "task"];
    const keys = questionKeys(catalogue, state.task, state.facts, state.backend);
    if (keys.resources.length) stages.push("resources");
    if (keys.signals.length) stages.push("signals");
    return stages;
  }
  function factPanel(keys) {
    const panel = element("div", undefined, "guide-facts");
    for (const key of keys) {
      const [title, help] = facts[key];
      const field = options(title, "fact-" + key, [[true, "Yes"], [false, "No"], [null, "I don't know"]],
        state.facts[key] ?? null, value => {
          state.facts[key] = value;
          if (Object.values(catalogue.facts).some(fact => fact.showIf === key)) {
            render();
            root.querySelector(`[name="fact-${key}"]:checked`).focus();
          }
        });
      field.querySelector("legend").append(element("small", help));
      panel.append(field);
    }
    return panel;
  }
  function options(title, name, choices, value, onChange) {
    const field = element("fieldset");
    field.append(element("legend", title));
    const list = element("div", undefined, "guide-options");
    for (const [key, label, help] of choices) {
      const wrapper = element("label", undefined, "guide-option");
      const input = document.createElement("input");
      input.type = "radio"; input.name = name; input.value = String(key);
      input.checked = key === value;
      input.addEventListener("change", () => onChange(key));
      const copy = element("span", label);
      if (help) copy.append(element("small", help));
      wrapper.append(input, copy); list.append(wrapper);
    }
    field.append(list);
    return field;
  }
  function button(label, action, style) {
    const node = element("button", label, style);
    node.type = "button"; node.addEventListener("click", action);
    return node;
  }
  function selection(key, value) {
    if (state[key] !== value) {
      if (key === "backend") state.task = null;
      state.facts = {};
    }
    state[key] = value;
    render();
    root.querySelector(`[name="${key}"]:checked`).focus();
  }
  function repositoryLink(path, text) {
    const node = link(text, catalogue.repositoryBlobUrl + path + "?ref_type=heads");
    node.className = "guide-download";
    return node;
  }
  function resourceCard(example) {
    const card = element("article", undefined, "guide-card");
    const notebook = example.path.endsWith(".ipynb");
    const adapter = example.path.startsWith("src/");
    card.append(element("span", notebook ? "NOTEBOOK · FOLLOW STEP BY STEP" : adapter ? "MODEL ADAPTER · REFERENCE" : "PYTHON EXAMPLE · ADAPT TO YOUR DATA", "guide-tag"));
    if (adapter) card.append(element("p", "There is no complete walkthrough for this task here yet. This adapter is a reference for connecting your model."));
    card.append(element("h4", example.purpose));
    if (example.backend !== state.backend && state.backend !== "other") {
      card.append(element("p", "This example uses " + catalogue.backends[example.backend] + "; adapt its model-loading part to your setup."));
    }
    card.append(element("small", example.path));
    card.append(repositoryLink(example.path, notebook ? "View notebook on GitLab" : adapter ? "View adapter source on GitLab" : "View Python example on GitLab"));
    return card;
  }
  function attackCard(result) {
    const requirement = key => [key, ...(result.conditionalRequires?.[key] || [])]
      .map(item => facts[item]?.[0] || item).join(" AND ");
    const card = element("article", undefined, "guide-card");
    card.append(element("h4", result.name));
    card.append(element("p", result.brief || "An approach to explore with PANAME."));
    card.append(element("p", "Computational cost: " + result.computation));
    const statuses = {validated: ["✓", "Validated"], to_check: ["?", "To check"], not_validated: ["✗", "Not validated"]};
    const list = element("ul", undefined, "guide-requirements");
    for (const item of result.requirements) {
      const [symbol, label] = statuses[item.status];
      const row = element("li", undefined, "guide-requirement guide-requirement-" + item.status);
      const icon = element("span", symbol, "guide-requirement-icon");
      icon.setAttribute("aria-hidden", "true");
      const text = item.keys.map(key => "(" + requirement(key) + ")").join(" OR ");
      const copy = element("span", label + ": " + text);
      if (result.wrapperMissing.some(group => group === item.keys)) {
        copy.append(element("small", "The selected wrapper does not provide this signal."));
      }
      row.append(icon, copy);
      list.append(row);
    }
    card.append(list);
    if (result.configuration) card.append(element("p", result.configuration));
    const reference = link("View API reference", result.apiReference);
    reference.className = "guide-download";
    card.append(reference);
    return card;
  }
  // Match both task and backend: a framework alone does not establish compatibility.
  function backendKeys() {
    return Object.keys(catalogue.backends);
  }

  function connection(target) {
    const wrapper = matchingWrapper(catalogue, state);
    target.append(element("p", "A wrapper connects your model to PANAME and exposes the signals used by extraction techniques."));
    if (wrapper) {
      const card = element("article", undefined, "guide-card");
      card.append(element("h4", wrapper.name));
      card.append(element("p", wrapper.outputs));
      card.append(repositoryLink("src/paname/signal_extraction/model_wrappers/" + wrapper.file, "View wrapper on GitLab"));
      target.append(card);
      target.append(element("p", "Check that the wrapper exposes the signals required by your chosen extraction technique with your model and data."));
    } else {
      target.append(element("p", "No ready-to-use wrapper is listed here for this task and backend. Follow the custom model notebook to connect your model and expose the required signals."));
    }
    target.append(repositoryLink(catalogue.customNotebook, "Tutorial: connect your own model"));
  }

  function examples(target) {
    const examples = catalogue.examples.filter(example => !example.path.startsWith("src/") && example.tasks.includes(state.task) &&
      example.families.some(family => families().includes(family)));
    examples.sort((a, b) => Number(b.backend === state.backend) - Number(a.backend === state.backend) ||
      Number(b.path.endsWith(".ipynb")) - Number(a.path.endsWith(".ipynb")));
    const selected = [];
    for (const example of examples) {
      if (selected.some(item => item.path === example.path)) continue;
      selected.push(example);
      if (selected.length === 2) break;
    }
    for (const example of selected) target.append(resourceCard(example));
    if (!selected.length) {
      target.append(element("p", "There is no matching walkthrough in this catalogue. The custom model notebook explains how to connect a new model to PANAME."));
      target.append(repositoryLink(catalogue.customNotebook, "View the custom model notebook on GitLab"));
    }
    target.append(element("p", "Start with the example's model and small dataset, then adapt it to your model and data. Read its first cells for any additional packages or model downloads."));
    target.append(link("Installation instructions", "installation.html"));
  }

  function approaches(target) {
    target.append(element("p", "Within each compatibility level, start with MIAs that score signals without training an attack classifier. These are ordered by the qualitative computational costs described in their API documentation. Learned classifiers and extraction approaches follow. This order does not rank attack effectiveness."));
    const recommendations = evaluate(catalogue, {...state, families: families()});
    const available = recommendations.filter(result => result.status !== "incompatible");
    for (const result of available.slice(0, 3)) target.append(attackCard(result));
    if (!available.length) {
      target.append(element("p", "The catalogue does not identify a method for this task with your answers. This is not a conclusion about privacy: check the model outputs with the custom model notebook or explore the catalogue."));
    }
    if (available.length > 3) {
      const more = element("details");
      more.append(element("summary", "Extraction tests you could try after you have tried the above"));
      more.append(element("p", "After trying the approaches above, you can explore these additional extraction tests. They may require extra data, additional trained models or more queries."));
      for (const result of available.slice(3)) more.append(attackCard(result));
      target.append(more);
    }
    const blocked = recommendations.filter(result => result.tasks.includes(state.task) && result.status === "incompatible");
    if (blocked.length) {
      const details = element("details");
      details.append(element("summary", "Approaches with unmet requirements"));
      details.append(element("p", "These approaches have prerequisites that are not met by your answers or the selected wrapper. Review the requirements marked 'Not validated' before trying them."));
      for (const result of blocked) details.append(attackCard(result));
      target.append(details);
    }
    if (available.some(result => result.family === "reconstruction")) {
      target.append(element("p", "A generated candidate is not proof of a recovered training example. Check candidates against the actual training data when possible."));
    }
    if (available.some(result => result.family === "discoverable_extraction")) {
      target.append(link("Discoverable extraction: data and configuration", "discoverable_extraction.html"));
    }
    if (state.facts.shadow_training === true && state.facts.shadow_pool !== true) {
      target.append(element("p", "You can prepare shadow models, but the extraction techniques need a trained pool before they can run."));
      target.append(repositoryLink("examples/others/shadow_model_training_offline.py", "Tutorial: prepare shadow models"));
    }
    target.append(link("Learn how the approaches work", "theory.html"));
  }

  function results() {
    root.append(element("h2", "Suggested approaches for your use case"));
    root.append(element("p", catalogue.orientationNote));
    const summary = taskLabels[state.task][0] + " · " + catalogue.backends[state.backend];
    root.append(element("p", summary));
    const steps = [
      ["Explore an initial approach", approaches],
      ["Connect your model", connection],
      ["Open an example", examples],
    ];
    steps.forEach(([title, content], index) => {
      const section = element("section", undefined, "guide-result-step");
      const heading = element("h3", undefined, "guide-step-title");
      heading.id = "guide-result-step-" + (index + 1);
      section.setAttribute("aria-labelledby", heading.id);
      heading.append(element("span", String(index + 1), "guide-step-number"), element("span", title));
      section.append(heading);
      content(section);
      root.append(section);
    });
  }

  function render(focus = true) {
    root.replaceChildren();
    const stages = steps();
    const total = stages.length;
    const complete = state.step >= total;
    const stage = stages[state.step];
    const stageLabels = {task: "YOUR MODEL", resources: "YOUR KNOWLEDGE AND RESOURCES", signals: "YOUR MODEL ACCESS", backend: "YOUR WRAPPER"};
    root.append(element("p", complete ? "READY TO EXPLORE" : "STEP " + (state.step + 1) + " · " + stageLabels[stage], "guide-progress"));
    const progress = document.createElement("progress");
    progress.max = total; progress.value = complete ? total : state.step;
    progress.setAttribute("aria-label", "Questionnaire progress"); root.append(progress);
    if (complete) results();
    else if (stage === "task") {
      root.append(element("h2", "Your model's task"));
      root.append(element("p", catalogue.orientationNote));
      root.append(element("p", state.backend === "other"
        ? "Choose your task. You will need to check which signals your custom wrapper can expose."
        : "These tasks have a PANAME wrapper for " + catalogue.backends[state.backend] + ". Your choice determines the capabilities and resources asked about next."));
      const supported = taskKeys(catalogue, state.backend);
      root.append(options("Choose the closest task", "task", Object.entries(taskLabels)
        .filter(([key]) => supported.includes(key)).map(([key, labels]) => [key, ...labels]), state.task, value => selection("task", value)));
    } else if (stage === "backend") {
      root.append(element("h2", "Your wrapper / tool for using the model"));
      root.append(element("p", "A PANAME wrapper connects your model and exposes its outputs. Start with your tool: its wrappers determine the tasks, capabilities and resources asked about next. Choose 'I don't know / another tool' for a custom wrapper or if you are unsure."));
      const supported = backendKeys();
      const backends = Object.entries(catalogue.backends).filter(([key]) => key !== "other" && supported.includes(key));
      root.append(options("Choose your tool", "backend", [["other", "I don't know / another tool"], ...backends], state.backend, value => selection("backend", value)));
    } else {
      root.append(element("h2", stage === "resources" ? "Your knowledge and resources" : "Your model's capabilities"));
      if (stage === "resources") {
        root.append(element("p", "These statements cover the functional prerequisites for running an attack. They do not cover the data and resources needed to evaluate its performance."));
      }
      const wrapper = matchingWrapper(catalogue, state);
      if (wrapper) {
        root.append(element("p", "Selected wrapper: " + wrapper.name + ". " + wrapper.outputs));
      }
      root.append(element("p", "Answer yes, no, or I don't know."));
      root.append(factPanel(questionKeys(catalogue, state.task, state.facts, state.backend)[stage]));
    }

    const nav = element("div", undefined, "guide-nav");
    if (state.step > 0) nav.append(button("Back", () => { state.step = complete ? total - 1 : state.step - 1; render(); }));
    if (!complete) {
      const next = button(state.step + 1 >= total ? "See suggested approaches" : "Continue", () => {
        state.step += 1;
        render();
      }, "guide-primary");
      next.disabled = (stage === "task" && !taskKeys(catalogue, state.backend).includes(state.task)) ||
        (stage === "backend" && !backendKeys().includes(state.backend));
      nav.append(next);
    }
    if (state.step > 0) nav.append(button("Start again", () => {
      Object.assign(state, {task: null, backend: null, facts: {}, step: 0}); render();
    }, "guide-restart"));
    root.append(nav);
    const title = root.querySelector("h2");
    if (title) { title.tabIndex = -1; if (focus) title.focus({preventScroll: true}); }
  }
  render(false);
})();
