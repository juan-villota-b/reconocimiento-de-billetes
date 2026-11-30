<template>
  <footer
    v-if="!['cover', 'end', 'intro'].includes($nav.currentLayout)"
    class="absolute bottom-0 left-0 right-0 flex items-center justify-between gap-4 px-8 py-3 text-[9px] uppercase tracking-[0.16em] text-slate-400 border-t border-slate-200/80"
  >
    <span class="truncate max-w-[72%]">{{ $slidev.configs.title }}</span>
    <span class="shrink-0">{{ $nav.currentPage }} / {{ $nav.total }}</span>
  </footer>
</template>
