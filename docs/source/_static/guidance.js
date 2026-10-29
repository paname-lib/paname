/* SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
 * SPDX-License-Identifier: LicenseRef-PanameLicense
 */
(() => {
  "use strict";

  // Prerequisites and task restrictions come from PANAME's Python catalogue.
  // Preserve its three states: unknown answers never establish compatibility.
  function evaluate(catalogue, profile) {
    const order = {compatible: 0, needs_information: 1, incompatible: 2};
    return Object.entries(catalogue.attacks)
      .filter(([, spec]) => profile.families.includes(spec.family))
      .map(([name, spec]) => {
        const missing = [], unknown = [];
        if (!spec.tasks.includes(profile.task)) missing.push("task");
        const groups = [...spec.requires.map(key => [key]), ...spec.any_of];
        for (const group of groups) {
          if (group.some(key => profile.facts[key] === true)) continue;
          (group.every(key => profile.facts[key] === false) ? missing : unknown).push(group);
        }
        return {name, ...spec, missing, unknown,
          status: missing.length ? "incompatible" : unknown.length ? "needs_information" : "compatible"};
      })
      .sort((a, b) => order[a.status] - order[b.status] || a.family.localeCompare(b.family) || a.name.localeCompare(b.name));
  }

  const resourceFacts = ["calibration", "population_data", "shadow_training", "shadow_pool", "shadow_data",
    "reference", "neighbors", "numeric_perturbations", "class_seeds", "true_labels", "image_pool"];

  function taskKeys(catalogue) {
    return [...Object.keys(catalogue.tasks), "other"];
  }

  function questionKeys(catalogue, task) {
    const relevant = Object.values(catalogue.attacks).filter(spec => spec.tasks.includes(task));
    const required = new Set(relevant.flatMap(spec => [...spec.requires, ...spec.any_of.flat()]));
    if (required.has("shadow_pool")) {
      required.add("shadow_training");
      required.add("population_data");
    }
    return {
      resources: resourceFacts.filter(key => required.has(key)),
      signals: [...required].filter(key => !resourceFacts.includes(key)),
    };
  }

  // Export the same decision rules used by the browser for offline verification.
  if (typeof module !== "undefined" && module.exports) module.exports = {evaluate, questionKeys, taskKeys};
  if (typeof document === "undefined") return;
  const root = document.getElementById("paname-guidance");
  const embedded = document.getElementById("paname-guidance-data");
  if (!root || !embedded) return;
  const catalogue = JSON.parse(embedded.textContent);
  const state = {task: null, backend: null, facts: {}, step: 0};
  const taskLabels = {
    causal_lm: ["Generate text", "For example, a language model that completes a sentence."],
    text_classification: ["Classify a text", "For example, decide whether a message is spam."],
    token_classification: ["Label words in a text", "For example, find names or places."],
    image_classification: ["Classify an image", "For example, recognise what is in a photograph."],
    tabular_classification: ["Classify rows in a table", "For example, predict a category from columns."],
    tabular_regression: ["Predict a number from a table", "For example, estimate a price."],
    diffusion: ["Generate images", "An image generation model based on diffusion."],
    other: ["Something else / I don't know", "Show me where to start adapting an example."],
  };
  // User-facing explanations, deliberately separate from implementation names.
  const facts = {
    loss: ["Can you measure an error (a loss) for each example?", "One value per example, using its correct answer when needed. An average over a whole batch is not enough."],
    logprobs: ["Can you get a probability for each word or token in a text you provide?", "The model must score your supplied text. Scores for generated words alone, or only the most likely words, are not enough."],
    predicted_labels: ["Can you obtain the category predicted by the model?", "For example, its answer is “cat” or “dog”. You do not need the probabilities for this question."],
    true_labels: ["Do you know the correct categories for your examples?", "These are the correct task answers, such as “cat”. They do not say whether an example was used for training."],
    text_generation: ["Can you ask the model to generate text?", "You can submit a prompt and receive generated text."],
    sampling: ["Can you control how the model generates text?", "For example, change the temperature and the number of candidate words (top-k)."],
    image_generation: ["Can you generate images and choose the generation settings?", "For example, choose the number of images, generation steps, image size and random seed."],
    image_pool: ["Do you have several generated images to compare?", "Use repeated generations made with comparable settings, grouped by prompt when appropriate."],
    logits: ["Can you obtain a fixed-size vector of class scores (logits) for each example?", "For example, one score per class. Variable-length token logits are a different signal."],
    embeddings: ["Can you extract a fixed-size numerical representation for each example?", "The embeddings must have consistent dimensions across examples and be usable by the attack model."],
    gradients: ["Can you extract the last layer's loss gradients for each example?", "This requires access to the model's gradients for individual inputs."],
    calibration: ["Do you have examples with known training membership for the target model?", "Include both training members and non-members for fitting an attack model, separate from the final evaluation data."],
    population_data: ["Can you obtain labelled examples representative of the training distribution?", "These can help prepare shadow models and provide RMIA's comparison population. Suitable audit examples can also serve as that population."],
    shadow_training: ["Can you train additional models on representative data?", "This helps prepare shadow models. It does not mean that a trained pool is already available to PANAME."],
    shadow_pool: ["Do you already have a prepared pool of trained shadow models?", "The models must expose compatible signals, with known membership masks for their training subsets. PANAME currently expects you to prepare this pool."],
    shadow_data: ["Do you have the data and membership information associated with those shadow models?", "Provide samples compatible with the shadow pool and its IN/OUT membership masks."],
    reference: ["Do you have a reference model trained on data from the same distribution?", "Ideally its training data are disjoint from the target's. It must provide a loss for the same examples with compatible preprocessing."],
    numeric_perturbations: ["Can you repeatedly query the model on slightly modified numerical inputs?", "Check valid input bounds, preprocessing and your query budget."],
    class_seeds: ["Do you have at least one input predicted as each class?", "MultiTargetHSJA needs the number of classes and seed examples predicted as every class."],
    neighbors: ["Can you generate close variants of the texts you want to test?", "Provide a text-neighbour generator, typically using an additional masked language model."],
  };
  const brief = {
    Loss: "Use the error on each example as an initial membership score.",
    Perplexity: "Use how predictable a supplied text is to the language model.",
    "Min-k-prob": "Examine the least predictable parts of a supplied text.",
    "Z-lib": "Compare text predictability with how easily the text compresses.",
    LLMReconstruction: "Generate candidate texts and score them to look for possible training examples.",
    DiffusionReconstruction: "Generate candidate images and look for strongly repeated patterns.",
    DiffusionCliqueMIA: "Look for groups of very similar images in a pool of generations.",
    NoiseLabelOnly: "Observe how predictions change when inputs are slightly modified.",
    MultiTargetHSJA: "Explore changes to predictions near a classifier's decision boundaries.",
    "Reference-based": "Compare example losses with a suitable reference model.",
    Neighborhood: "Compare each text with variations of that text.",
    "direct-attack-model": "Learn a membership decision from examples with known membership.",
    "shadow-attack-model": "Learn a membership decision using additional trained models.",
    LiRA: "Compare a classifier with additional models trained on known subsets.",
    RMIA: "Compare classifier scores using additional models and comparison data.",
  };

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
  function families() { return ["mia", "reconstruction"]; }
  function steps() {
    const stages = ["task"];
    if (state.task === "other") return stages;
    const keys = questionKeys(catalogue, state.task);
    if (keys.resources.length) stages.push("resources");
    if (keys.signals.length) stages.push("signals");
    stages.push("backend");
    return stages;
  }
  function factPanel(keys) {
    const panel = element("div", undefined, "guide-facts");
    for (const key of keys) {
      const [title, help] = facts[key];
      const field = options(title, "fact-" + key, [[true, "Yes"], [false, "No"], [null, "I don't know"]],
        state.facts[key] ?? null, value => { state.facts[key] = value; });
      field.append(element("small", help));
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
    state[key] = value;
    if (key === "task") { state.backend = null; state.facts = {}; }
    const next = root.querySelector(".guide-primary");
    if (next) next.disabled = false;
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
    card.append(element("h3", example.purpose));
    if (example.backend !== state.backend && state.backend !== "other") {
      card.append(element("p", "This example uses " + catalogue.backends[example.backend] + "; adapt its model-loading part to your setup."));
    }
    card.append(element("small", example.path));
    card.append(repositoryLink(example.path, notebook ? "View notebook on GitLab" : adapter ? "View adapter source on GitLab" : "View Python example on GitLab"));
    return card;
  }
  function attackCard(result) {
    const card = element("article", undefined, "guide-card");
    card.append(element("span", result.status === "compatible" ? "POSSIBLE WITH YOUR ANSWERS" : "CHECK BEFORE TRYING", "guide-tag"));
    card.append(element("h3", result.name));
    card.append(element("p", brief[result.name] || "An approach to explore with PANAME."));
    card.append(repositoryLink(result.source, "View extraction technique on GitLab"));
    if (result.unknown.length) {
      const list = element("ul");
      card.append(element("p", "You still need to check:"));
      for (const group of result.unknown) {
        list.append(element("li", group.map(key => facts[key]?.[0] || key).join(" OR ")));
      }
      card.append(list);
    }
    return card;
  }
  // Match both task and backend: a framework alone does not establish compatibility.
  const wrappers = [
    {backend: "huggingface", tasks: ["causal_lm"], name: "HuggingfaceCausalLMWrapper",
      supportsReconstruction: true,
      file: "huggingface_lm.py", outputs: "Per-example loss, token log probabilities and text generation. Embeddings depend on model support and may need fixed-size aggregation."},
    {backend: "huggingface", tasks: ["token_classification"], name: "HuggingfaceTokenClassificationWrapper",
      file: "huggingface_token_classification.py", outputs: "Per-example loss, per-token logits and last-layer loss gradients, with word-to-token label alignment. Per-token logits need adaptation for fixed-size attack features."},
    {backend: "torch", tasks: ["image_classification", "text_classification", "tabular_classification"], name: "TorchClassifierWrapper",
      file: "torch_classifier.py", outputs: "Per-example loss, logits, true and predicted labels, and last-layer loss gradients. Prepare inputs as TorchBatch objects."},
    {backend: "onnx", tasks: ["image_classification", "text_classification", "tabular_classification"], name: "ONNXWrapper",
      file: "onnx_classifier.py", outputs: "Per-example loss and logits. Configure input/output processing and the loss function for your model."},
    {backend: "sklearn", tasks: ["tabular_classification"], name: "ScikitClassifierWrapper",
      file: "sklearn.py", outputs: "Per-example loss, class scores, and true and predicted labels."},
    {backend: "sklearn", tasks: ["tabular_regression"], name: "ScikitRegressorWrapper",
      file: "sklearn.py", outputs: "Per-example regression loss."},
    {backend: "gguf", tasks: ["causal_lm"], name: "GGUFModelWrapper",
      supportsReconstruction: true,
      file: "gguf_lm.py", outputs: "Per-example loss, token logits and log probabilities, and text generation. Requires the gguf-llm extra."},
    {backend: "vllm", tasks: ["causal_lm"], name: "VllmModelWrapper",
      supportsReconstruction: true,
      file: "vllm_offline_lm.py", outputs: "Per-example loss, token log probabilities and text generation. Requires CUDA and the vllm-llm extra."},
    {backend: "api", tasks: ["causal_lm"], name: "OpenAICompatibleLLMWrapper",
      file: "online_api_lm.py", outputs: "Per-example loss and token log probabilities when the API can score supplied text. Check the endpoint requirements in the wrapper."},
    {backend: "diffusers", tasks: ["diffusion"], name: "DiffusersTextToImageWrapper",
      supportsReconstruction: true,
      file: "huggingface_diffuser.py", outputs: "Image generation with configurable sampling settings. Requires the diffusion extra."},
  ];

  function backendKeys() {
    return Object.keys(catalogue.backends);
  }

  function connection() {
    const wrapper = wrappers.find(item => item.backend === state.backend && item.tasks.includes(state.task));
    root.append(element("p", "A wrapper connects your model to PANAME and exposes the signals used by extraction techniques."));
    if (wrapper) {
      const card = element("article", undefined, "guide-card");
      card.append(element("h3", wrapper.name));
      card.append(element("p", wrapper.outputs));
      card.append(repositoryLink("src/paname/signal_extraction/model_wrappers/" + wrapper.file, "View wrapper on GitLab"));
      root.append(card);
      root.append(element("p", "Check that the wrapper exposes the signals required by your chosen extraction technique with your model and data."));
    } else {
      root.append(element("p", "No ready-to-use wrapper is listed here for this task and backend. Follow the custom model notebook to connect your model and expose the required signals."));
    }
    root.append(repositoryLink(catalogue.customNotebook, "Tutorial: connect your own model"));
  }

  function examples() {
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
    for (const example of selected) root.append(resourceCard(example));
    if (!selected.length) {
      root.append(element("p", "There is no matching walkthrough in this catalogue. The custom model notebook explains how to connect a new model to PANAME."));
      root.append(repositoryLink(catalogue.customNotebook, "View the custom model notebook on GitLab"));
    }
    root.append(element("p", "Start with the example's model and small dataset, then adapt it to your model and data. Read its first cells for any additional packages or model downloads."));
    root.append(link("Installation instructions", "installation.html"));
  }

  function approaches() {
    const recommendations = evaluate(catalogue, {task: state.task, families: families(), facts: state.facts});
    const available = recommendations.filter(result => result.status !== "incompatible");
    available.sort((a, b) => Number(a.status !== "compatible") - Number(b.status !== "compatible") ||
      a.unknown.length - b.unknown.length || a.requires.length - b.requires.length);
    for (const result of available.slice(0, 3)) root.append(attackCard(result));
    if (!available.length) {
      root.append(element("p", "The catalogue does not identify a method for this task with your answers. This is not a conclusion about privacy: check the model outputs with the custom model notebook or explore the catalogue."));
    }
    if (available.length > 3) {
      const more = element("details");
      more.append(element("summary", "Other approaches to explore"));
      more.append(element("p", "These can need extra data, additional trained models or more queries."));
      for (const result of available.slice(3)) more.append(attackCard(result));
      root.append(more);
    }
    if (available.some(result => result.family === "reconstruction")) {
      root.append(element("p", "A generated candidate is not proof of a recovered training example. Check candidates against the actual training data when possible."));
    }
    if (state.facts.shadow_training === true && state.facts.shadow_pool !== true) {
      root.append(element("p", "You can prepare shadow models, but the extraction techniques need a trained pool before they can run."));
      root.append(repositoryLink("examples/shadow_model_training_offline.py", "Tutorial: prepare shadow models"));
    }
    root.append(link("Learn how the approaches work", "theory.html"));
  }

  function results() {
    root.append(element("h2", "Your starting point"));
    const summary = state.task === "other" ? "Your model needs a closer look." :
      taskLabels[state.task][0] + " · " + catalogue.backends[state.backend];
    root.append(element("p", summary));
    let section = 1;
    if (state.task !== "other") {
      root.append(element("h3", section++ + ". Explore an initial approach"));
      approaches();
    }
    root.append(element("h3", section++ + ". Connect your model"));
    connection();
    root.append(element("h3", section + ". Open an example"));
    examples();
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
      root.append(element("h2", "What does your model do?"));
      const supported = taskKeys(catalogue);
      root.append(options("Choose the closest task", "task", Object.entries(taskLabels)
        .filter(([key]) => supported.includes(key)).map(([key, labels]) => [key, ...labels]), state.task, value => selection("task", value)));
    } else if (stage === "backend") {
      root.append(element("h2", "How do you use the model?"));
      root.append(element("p", "This selects a wrapper and prioritises examples. Your backend does not change which extraction techniques match your answers."));
      const supported = backendKeys();
      const backends = Object.entries(catalogue.backends).filter(([key]) => key !== "other" && supported.includes(key));
      root.append(options("Choose your tool", "backend", [["other", "I don't know / another tool"], ...backends], state.backend, value => selection("backend", value)));
    } else {
      root.append(element("h2", stage === "resources" ? "What knowledge and resources do you have?" : "What can you obtain from your model?"));
      root.append(element("p", "Answer yes, no, or I don't know. Unknown answers remain points to check."));
      root.append(factPanel(questionKeys(catalogue, state.task)[stage]));
    }

    const nav = element("div", undefined, "guide-nav");
    if (state.step > 0) nav.append(button("Back", () => { state.step = complete ? total - 1 : state.step - 1; render(); }));
    if (!complete) {
      const next = button(state.step + 1 >= total ? "See my starting point" : "Continue", () => {
        state.step += 1;
        render();
      }, "guide-primary");
      next.disabled = (stage === "task" && !taskKeys(catalogue).includes(state.task)) ||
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
