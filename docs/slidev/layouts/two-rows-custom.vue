<!--
  Usage:

```md
---
layout: two-rows
---

# top

This shows on the top

::top::

# bottom

This shows on the bottom
```

-->

<script setup lang="ts">
const props = defineProps({
  class: {
    type: String,
  },
  layoutClass: {
    type: String,
  },
})
</script>

<template>
  <div class="slidev-layout two-rows w-full h-full grid grid-rows-2" :class="props.layoutClass">
    <div class="row" :class="props.class">
      <slot name="top"></slot>
    </div>
    <div class="row" :class="props.class">
      <slot name="bottom"></slot>
    </div>
  </div>
</template>


<!--
<style scoped>
.two-rows-layout {
  display: flex;
  flex-direction: column;
  height: 100%;
}

.row {
  flex: 1;
  border: 1px solid #ddd;
  padding: 10px;
  margin-bottom: 10px;
}

.row:first-child {
  margin-top: 45px;
}

.row:last-child {
  margin-bottom: 20px;
}
</style>
-->