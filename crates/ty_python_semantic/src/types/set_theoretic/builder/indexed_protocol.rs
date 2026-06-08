use super::{InnerIntersectionBuilder, IntersectionBuilder};
use crate::Db;
use crate::types::Type;
use crate::types::tuple::{TupleSpec, TupleSpecBuilder, TupleType};
use crate::types::visitor::any_over_type;
use rustc_hash::FxHashSet;

/// Return whether tuple or protocol elements can be refined set-theoretically.
///
/// Dynamic types can be hidden behind aliases, so checking only the top-level types is insufficient.
fn all_elements_are_static(db: &dyn Db, elements: &[Type<'_>]) -> bool {
    elements
        .iter()
        .all(|element| !any_over_type(db, *element, true, |ty| ty.is_dynamic()))
}

/// Build an intersection used while simplifying indexed-protocol complements.
///
/// This can simplify ordinary intersections, but must leave nested indexed-protocol complements
/// symbolic so that the outer fixed-point pass remains in control.
fn build_indexed_protocol_simplification_intersection<'db>(
    db: &'db dyn Db,
    positives: impl IntoIterator<Item = Type<'db>>,
    negatives: impl IntoIterator<Item = Type<'db>>,
) -> Type<'db> {
    let mut builder = IntersectionBuilder::new(db).positive_elements(positives);
    for negative in negatives {
        builder = builder.add_negative(negative);
    }
    builder.build_without_indexed_protocol_simplification()
}

#[derive(Debug, Eq, PartialEq)]
enum TupleProtocolComplement<'db> {
    NotApplicable,
    Redundant,
    Eliminated,
    Refined(Vec<Type<'db>>),
    Ambiguous,
}

struct IndexedProtocolConstraint<'db> {
    protocol: Type<'db>,
    elements: Box<[Type<'db>]>,
}

/// Refine a tuple specialization using finite indexed constraints from a protocol.
///
/// Returns `None` when `ty` is not a tuple specialization, `Some(Never)` when the tuple shape is
/// disjoint from the protocol, and the refined tuple type otherwise.
///
/// This intentionally assumes that tuple subclasses preserve the relationship between iteration
/// and indexing provided by the builtin `tuple` class. A tuple subclass can override `__iter__` so
/// that a sequence pattern observes different element types than inherited indexing does, making
/// this refinement unsound for that subclass. We accept this limitation to retain precise
/// narrowing for ordinary tuple annotations.
fn refine_tuple_with_indexed_protocol<'db>(
    db: &'db dyn Db,
    ty: Type<'db>,
    protocol_elements: &[Type<'db>],
) -> Option<Type<'db>> {
    if !all_elements_are_static(db, protocol_elements) {
        return None;
    }

    let Type::NominalInstance(instance) = ty else {
        return None;
    };

    let tuple = instance.own_tuple_spec(db)?;
    if !all_elements_are_static(db, tuple.all_elements()) {
        return None;
    }

    let protocol_tuple = TupleSpec::heterogeneous(protocol_elements.iter().copied());
    let Some(refined) = TupleSpecBuilder::from(tuple.as_ref()).intersect(db, &protocol_tuple)
    else {
        return Some(Type::Never);
    };

    Some(Type::tuple(TupleType::new(db, &refined.build())))
}

pub(super) fn refine_tuple_protocol_intersection<'db>(
    db: &'db dyn Db,
    left: Type<'db>,
    right: Type<'db>,
) -> Option<Type<'db>> {
    let ((Type::ProtocolInstance(protocol), tuple) | (tuple, Type::ProtocolInstance(protocol))) =
        (left, right)
    else {
        return None;
    };
    let indexed = protocol.finite_indexed_constraint(db)?;
    refine_tuple_with_indexed_protocol(db, tuple, &indexed)
}

/// Simplify subtraction of finite indexed constraints from a fixed-length tuple type.
fn tuple_protocol_complement<'db>(
    db: &'db dyn Db,
    ty: Type<'db>,
    protocol_elements: &[Type<'db>],
) -> TupleProtocolComplement<'db> {
    if !all_elements_are_static(db, protocol_elements) {
        return TupleProtocolComplement::NotApplicable;
    }

    let Type::NominalInstance(instance) = ty else {
        return TupleProtocolComplement::NotApplicable;
    };
    let Some(tuple) = instance.own_tuple_spec(db) else {
        return TupleProtocolComplement::NotApplicable;
    };
    let TupleSpec::Fixed(tuple) = tuple.as_ref() else {
        return TupleProtocolComplement::NotApplicable;
    };
    if !all_elements_are_static(db, tuple.all_elements()) {
        return TupleProtocolComplement::NotApplicable;
    }

    if tuple.len() != protocol_elements.len() {
        return TupleProtocolComplement::Redundant;
    }

    let mut refinement = None;
    for (index, (element, protocol_element)) in tuple
        .all_elements()
        .iter()
        .zip(protocol_elements)
        .enumerate()
    {
        if element.is_disjoint_from(db, *protocol_element) {
            return TupleProtocolComplement::Redundant;
        }
        if element.is_subtype_of(db, *protocol_element) {
            continue;
        }

        let remaining_element =
            build_indexed_protocol_simplification_intersection(db, [*element], [*protocol_element]);
        if remaining_element.is_never() {
            continue;
        }
        if refinement.is_some() {
            return TupleProtocolComplement::Ambiguous;
        }
        refinement = Some((index, remaining_element));
    }

    let Some((index, remaining_element)) = refinement else {
        return TupleProtocolComplement::Eliminated;
    };
    let mut elements = tuple.all_elements().to_vec();
    elements[index] = remaining_element;
    TupleProtocolComplement::Refined(elements)
}

impl<'db> IntersectionBuilder<'db> {
    pub(super) fn simplify_indexed_protocol_negatives(mut self) -> Self {
        let protocols = self.indexed_protocol_constraints();
        if protocols.is_empty() {
            return self;
        }

        let db = self.db;
        self.intersections = self
            .intersections
            .into_iter()
            .filter_map(|inner| inner.simplify_indexed_protocol_negatives(db, &protocols))
            .collect();
        self
    }

    fn indexed_protocol_constraints(&self) -> Vec<IndexedProtocolConstraint<'db>> {
        let mut seen_protocols = FxHashSet::default();
        let mut constraints = Vec::new();

        for negative in self
            .intersections
            .iter()
            .flat_map(|inner| inner.negative.iter())
        {
            let Type::ProtocolInstance(protocol) = negative else {
                continue;
            };
            if !seen_protocols.insert(*negative) {
                continue;
            }
            let Some(elements) = protocol.finite_indexed_constraint(self.db) else {
                continue;
            };
            if !all_elements_are_static(self.db, &elements) {
                continue;
            }
            constraints.push(IndexedProtocolConstraint {
                protocol: *negative,
                elements,
            });
        }

        constraints
    }
}

impl<'db> InnerIntersectionBuilder<'db> {
    fn static_tuple_intersection(
        &self,
        db: &'db dyn Db,
    ) -> Result<Option<(Vec<usize>, Type<'db>)>, ()> {
        let mut positive_indices = Vec::new();
        let mut intersection: Option<TupleSpecBuilder<'db>> = None;

        for (positive_index, positive) in self.positive.iter().enumerate() {
            let Type::NominalInstance(instance) = positive else {
                continue;
            };
            let Some(tuple) = instance.own_tuple_spec(db) else {
                continue;
            };
            if !all_elements_are_static(db, tuple.all_elements()) {
                continue;
            }

            positive_indices.push(positive_index);
            intersection = Some(match intersection {
                Some(intersection) => intersection.intersect(db, tuple.as_ref()).ok_or(())?,
                None => TupleSpecBuilder::from(tuple.as_ref()),
            });
        }

        let Some(intersection) = intersection else {
            return Ok(None);
        };
        let intersection = intersection.build();
        if let TupleSpec::Fixed(tuple) = &intersection
            && tuple.all_elements().iter().any(Type::is_never)
        {
            return Err(());
        }
        Ok(Some((
            positive_indices,
            Type::tuple(TupleType::new(db, &intersection)),
        )))
    }

    fn simplify_indexed_protocol_negatives(
        mut self,
        db: &'db dyn Db,
        protocols: &[IndexedProtocolConstraint<'db>],
    ) -> Option<Self> {
        // A negative exact-sequence protocol is a clause over tuple positions. Propagate clauses
        // with one unresolved position until reaching a fixed point; clauses with multiple
        // unresolved positions remain symbolic instead of being expanded into a union.
        loop {
            let mut changed = false;

            for constraint in protocols {
                if !self.negative.contains(&constraint.protocol) {
                    continue;
                }

                let (positive_indices, tuple) = match self.static_tuple_intersection(db) {
                    Ok(Some(intersection)) => intersection,
                    Ok(None) => continue,
                    Err(()) => return None,
                };
                match tuple_protocol_complement(db, tuple, &constraint.elements) {
                    TupleProtocolComplement::NotApplicable | TupleProtocolComplement::Ambiguous => {
                        continue;
                    }
                    TupleProtocolComplement::Redundant => {}
                    TupleProtocolComplement::Eliminated => return None,
                    TupleProtocolComplement::Refined(elements) => {
                        for positive_index in positive_indices.into_iter().rev() {
                            self.positive.swap_remove_index(positive_index);
                        }
                        self.add_positive(db, Type::heterogeneous_tuple(db, elements));
                        if self.positive.contains(&Type::Never) {
                            return None;
                        }
                    }
                }
                self.negative.swap_remove(&constraint.protocol);
                changed = true;
            }

            if !changed {
                return Some(self);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IntersectionBuilder, TupleProtocolComplement, tuple_protocol_complement};
    use crate::db::tests::{TestDb, setup_db};
    use crate::types::match_pattern::exact_sequence_pattern_type;
    use crate::types::{KnownClass, Type, UnionType};

    fn exact_sequence_protocol<'db>(db: &'db TestDb, elements: &[Type<'db>]) -> Type<'db> {
        let Type::Intersection(pattern) = exact_sequence_pattern_type(db, elements.iter().copied())
        else {
            panic!("Expected exact sequence pattern to be an intersection");
        };
        *pattern
            .positive(db)
            .iter()
            .find(|positive| matches!(positive, Type::ProtocolInstance(_)))
            .expect("Expected exact sequence pattern to contain a protocol")
    }

    #[test]
    fn tuple_protocol_complement_refines_single_remaining_element() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let tuple = Type::heterogeneous_tuple(&db, [element, element]);

        assert_eq!(
            tuple_protocol_complement(&db, tuple, &[Type::object(), str]),
            TupleProtocolComplement::Refined(vec![element, int])
        );
    }

    #[test]
    fn tuple_protocol_complement_with_multiple_remaining_elements_is_ambiguous() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let tuple = Type::heterogeneous_tuple(&db, [element, element]);

        assert_eq!(
            tuple_protocol_complement(&db, tuple, &[int, str]),
            TupleProtocolComplement::Ambiguous
        );
    }

    #[test]
    fn tuple_protocol_complements_propagate_to_fixed_point() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let tuple = Type::heterogeneous_tuple(&db, [UnionType::from_two_elements(&db, int, str)]);
        let int_protocol = exact_sequence_protocol(&db, &[int]);
        let str_protocol = exact_sequence_protocol(&db, &[str]);

        for [first, second] in [[int_protocol, str_protocol], [str_protocol, int_protocol]] {
            let result = IntersectionBuilder::new(&db)
                .add_positive(tuple)
                .add_negative(first)
                .add_negative(second)
                .build();
            assert!(result.is_never());
        }
    }

    #[test]
    fn ambiguous_tuple_protocol_complement_remains_symbolic() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let tuple = Type::heterogeneous_tuple(&db, [element, element]);
        let protocol = exact_sequence_protocol(&db, &[int, str]);

        let result = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(protocol)
            .build();
        let Type::Intersection(result) = result else {
            panic!("Expected ambiguous tuple complement to remain symbolic");
        };
        assert!(result.negative(&db).contains(&protocol));
    }

    #[test]
    fn large_ambiguous_tuple_protocol_complement_remains_symbolic() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = 1_024;
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let protocol = exact_sequence_protocol(&db, &vec![int; length]);

        let result = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(protocol)
            .build();
        let Type::Intersection(result) = result else {
            panic!("Expected ambiguous tuple complement to remain symbolic");
        };
        assert!(result.negative(&db).contains(&protocol));
    }

    #[test]
    fn eliminating_tuple_protocol_precedes_ambiguous_constraints() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = 8;
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let int_protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let str_protocol = exact_sequence_protocol(&db, &vec![str; length]);
        let object_protocol = exact_sequence_protocol(&db, &vec![Type::object(); length]);

        for protocols in [
            [int_protocol, str_protocol, object_protocol],
            [int_protocol, object_protocol, str_protocol],
            [str_protocol, int_protocol, object_protocol],
            [str_protocol, object_protocol, int_protocol],
            [object_protocol, int_protocol, str_protocol],
            [object_protocol, str_protocol, int_protocol],
        ] {
            let result = IntersectionBuilder::new(&db)
                .add_positive(tuple)
                .add_negative(protocols[0])
                .add_negative(protocols[1])
                .add_negative(protocols[2])
                .build();
            assert!(result.is_never());
        }
    }

    #[test]
    fn tuple_protocol_complement_considers_all_positive_tuples() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let int_or_str = UnionType::from_two_elements(&db, int, str);
        let expansive = Type::heterogeneous_tuple(&db, [int_or_str, int_or_str]);
        let disjoint = Type::heterogeneous_tuple(&db, [str, Type::object()]);
        let protocol = exact_sequence_protocol(&db, &[int, int]);
        let build = |first, second, negative| {
            let mut builder = IntersectionBuilder::new(&db)
                .add_positive(first)
                .add_positive(second);
            if negative {
                builder = builder.add_negative(protocol);
            }
            builder.build()
        };

        for [first, second] in [[expansive, disjoint], [disjoint, expansive]] {
            let result = build(first, second, true);
            assert!(result.is_equivalent_to(&db, build(first, second, false)));
            let Type::Intersection(result) = result else {
                panic!("Expected both tuple constraints to remain in an intersection");
            };
            assert!(!result.negative(&db).contains(&protocol));
        }
    }

    #[test]
    fn tuple_protocol_complement_combines_positive_tuple_constraints() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let int_or_str = UnionType::from_two_elements(&db, int, str);
        let first_tuple = Type::heterogeneous_tuple(&db, [int_or_str, int_or_str]);
        let second_tuple = Type::heterogeneous_tuple(
            &db,
            [UnionType::from_two_elements(&db, int, bytes), int_or_str],
        );
        let expected = Type::heterogeneous_tuple(&db, [int, str]);
        let protocol = exact_sequence_protocol(&db, &[int, int]);

        for [first, second] in [[first_tuple, second_tuple], [second_tuple, first_tuple]] {
            let result = IntersectionBuilder::new(&db)
                .add_positive(first)
                .add_positive(second)
                .add_negative(protocol)
                .build();
            assert!(result.is_equivalent_to(&db, expected));
        }
    }

    #[test]
    fn simplification_keeps_nested_complement_symbolic() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = 8;
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let remaining =
            super::build_indexed_protocol_simplification_intersection(&db, [tuple], [protocol]);

        let Type::Intersection(remaining) = remaining else {
            panic!("Expected nested tuple complement to remain symbolic");
        };
        assert!(remaining.negative(&db).contains(&protocol));
    }
}
