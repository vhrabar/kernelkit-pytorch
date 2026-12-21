// The ROCm kernel images, pulled into _C_rocm with .incbin, and one table of them per kernel file.

// One image of the kernel file \kernels for \target: its bytes, its target name, and its row in the table being built.
// A row is a kernelkit::rocm::EmbeddedImage: the target name, the first byte and one past the last byte.
.macro kernelkit_image kernels, target
    .pushsection .rodata
    .balign 16
.Lbegin\@:
    .incbin "\kernels\()_\target\().img"
.Lend\@:
    .popsection

    .pushsection .rodata.str1.1, "aMS", @progbits, 1
.Lname\@:
    .asciz "\target"
    .popsection

    .quad .Lname\@, .Lbegin\@, .Lend\@
.endm

// The table of every image of the kernel file \kernels, and its row count.
.macro kernelkit_images kernels
    .section .data.rel.ro, "aw"
    .balign 8
    .globl kernelkit_\kernels\()_images
    .hidden kernelkit_\kernels\()_images
    .type kernelkit_\kernels\()_images, @object
kernelkit_\kernels\()_images:
    .irp target, KERNELKIT_IMAGE_TARGETS
    kernelkit_image \kernels, \target
    .endr
.Ltable_end\@:
    .size kernelkit_\kernels\()_images, .Ltable_end\@ - kernelkit_\kernels\()_images

    .section .rodata
    .balign 8
    .globl kernelkit_\kernels\()_image_count
    .hidden kernelkit_\kernels\()_image_count
    .type kernelkit_\kernels\()_image_count, @object
    .size kernelkit_\kernels\()_image_count, 8
kernelkit_\kernels\()_image_count:
    .quad (.Ltable_end\@ - kernelkit_\kernels\()_images) / 24
.endm

.irp kernels, KERNELKIT_IMAGE_KERNELS
kernelkit_images \kernels
.endr

.section .note.GNU-stack, "", @progbits
